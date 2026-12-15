import socket, time, struct, select, numpy as np, re, datetime, tqdm, multiprocessing, copy
import netifaces as ni, os, shlex, ipaddress
from subprocess import call, check_output, Popen, run as sp_run, PIPE, STDOUT, TimeoutExpired
from peering_measurements.helpers import *
from peering_measurements.config import *

PINGER = "sudo {}".format(PINGER_BIN)   # [onnet] path from config (PEERING_PINGER_BIN), was hardcoded

LOW_MEM = True

pop_to_outfn = lambda pop : os.path.join(TMP_DIR, "tcpdumpout_{}.txt".format(pop))
pop_to_errfn = lambda pop : os.path.join(TMP_DIR, "tcpdumperr_{}.txt".format(pop))   # [onnet] tcpdump's stderr, was /dev/null


def load_probe_blocklist(fn=None):
	"""[onnet] Destinations that must never be probed (acceptable use: complaints must lead to removal).
	One address or CIDR prefix per line, `#` starts a comment. A missing file is an empty list."""
	fn = PROBE_BLOCKLIST_FN if fn is None else fn
	nets = []
	if fn and os.path.exists(fn):
		for row in open(fn):
			row = row.split('#')[0].strip()
			if row == "": continue
			nets.append(ipaddress.ip_network(row, strict=False))   # a malformed line raises: never probe on a broken list
	return nets

def remove_blocklisted(dsts, nets):
	"""dsts without the addresses covered by `nets` (order kept), and the number removed."""
	if len(nets) == 0:
		return list(dsts), 0
	exact = set(str(n.network_address) for n in nets if n.num_addresses == 1)
	wide = [n for n in nets if n.num_addresses > 1]
	keep = []
	for dst in dsts:
		if dst in exact: continue
		if len(wide) > 0:
			try:
				a = ipaddress.ip_address(dst)
			except ValueError:
				a = None
			if a is not None and any(a.version == n.version and a in n for n in wide): continue
		keep.append(dst)
	return keep, len(dsts) - len(keep)

_PINGER_HAS_PAYLOAD = {}
def pinger_supports_payload():
	"""[onnet] True if the pinger binary knows -p/--payload (the stock Woutifier/pinger does not)."""
	if PINGER not in _PINGER_HAS_PAYLOAD:
		try:
			out = sp_run("{} --help".format(PINGER), shell=True, stdout=PIPE, stderr=STDOUT, timeout=30).stdout.decode(errors='replace')
		except Exception:
			out = ""
		_PINGER_HAS_PAYLOAD[PINGER] = '--payload' in out
	return _PINGER_HAS_PAYLOAD[PINGER]

def parse_ping_results(*args):
	pop, meas_ret, _id_to_meas_i, srcsdict, dstsdict, = args[0]
	n_rounds = len(_id_to_meas_i)
	for row in open(pop_to_outfn(pop), 'r'):
		# parse the measurements
		try:
			if "request" in row:
				rowre = re.search("(.+) IP (.+) \> (.+)\: ICMP echo request\, id (.+)\, seq", row)
				t,src,dst,_id = rowre.group(1), rowre.group(2), rowre.group(3),rowre.group(4).strip()
				which = 'start'
			elif "reply" in row: # ping reply to us
				rowre = re.search("(.+) IP (.+) \> (.+)\: ICMP echo reply\, id (.+)\, seq", row)
				t,dst,src,_id = rowre.group(1), rowre.group(2), rowre.group(3),rowre.group(4).strip()
				which = 'end'
			else:
				continue
		except AttributeError: # invalid line
			continue
		try:
			srcsdict[src]
		except KeyError:
			# not a ping from our program
			continue
		try:
			dstsdict[dst] # not a dst we're tracking, random noise
		except KeyError:
			continue
		try:
			_id = int(_id)
		except ValueError:
			# malformed string
			continue
		try:
			this_dst_meas_i = _id_to_meas_i[_id]
		except KeyError:
			# not a dst we're tracking, random noise
			continue
		try:
			t = datetime.datetime.strptime(t, '%H:%M:%S.%f').timestamp()
		except ValueError:
			continue
		try:
			meas_ret[src][dst]
		except KeyError:
			meas_ret[src][dst] = [{'pop': None, 't_start': None, 't_end': None, 'rtt': None} for _ in \
				range(n_rounds)]
		meas_ret[src][dst][this_dst_meas_i]["t_" + which] = float(t)
		if which == 'end':
			meas_ret[src][dst][this_dst_meas_i]['pop'] = pop
		meas_ret[src][dst][this_dst_meas_i][which + 'pop'] = pop
	# ## reduce size of transfer between processes by deleting empty information
	# to_del = []
	# for src in meas_ret:
	# 	for dst in meas_ret[src]:
	# 		for i,meas in enumerate(reversed(meas_ret[src][dst])):
	# 			if meas['t_end'] is None:
	# 				to_del.append((src,dst,n_rounds-i-1))
	# for src,dst,i in to_del:
	# 	del meas_ret[src][dst][i]
	# 	if len(meas_ret[src][dst]) == 0:
	# 		del meas_ret[src][dst]
	return meas_ret

pinger_outfn = lambda srci : os.path.join(TMP_DIR, "pinger_out_{}.txt".format(srci))
def _tail(fn, n=300):
	try:
		return " ".join(open(fn, 'r', errors='replace').read()[-n:].split())
	except OSError:
		return ""
def _count_lines(fn, needle):
	try:
		return sum(1 for row in open(fn, 'r', errors='replace') if needle in row)
	except OSError:
		return 0

class Pinger_Wrapper:
	def __init__(self, pops, pop_to_intf):
		self.pops = pops
		self.n_rounds = 3
		self.rate_limit = PINGER_RATE_PPS ## pps, of ONE pinger process (there is one per source prefix)
		self.max_total_pps = PINGER_MAX_TOTAL_PPS ## [onnet] pps of all pinger processes of one run() together; 0 = no cap
		self.problems = [] ## [onnet] what went wrong in the last run() (it is also printed)
		self.custom_table_start = 201
		self.src_to_table = {}
		self.bird_table = 20000
		self.pop_to_intf = pop_to_intf
	
	def tap_to_nexthop(self, tap):
		for pop, info in POP_INTERFACE_INFO.items():
			if info['dev'] == tap:
				return info['ip']

	#### NOTE -- if you kill the program and these don't delete properly, could cause problems
	#### so manually delete them from time to time
	def setup_iptable(self, ip_address, tap):
		if not CAREFUL:
			## set up rule that packets with source address ip_address should go out interface tap
			next_hop = self.tap_to_nexthop(tap)
			call("sudo ip rule add from {} table {}".format(ip_address, self.src_to_table[ip_address]), shell=True)
			call("sudo ip route add default via {} dev {} table {}".format(
				next_hop, tap, self.src_to_table[ip_address]), shell=True)
			call("sudo ip route flush cache", shell=True)

	def remove_iptable(self, ip_address, tap):
		if not CAREFUL:
			next_hop = self.tap_to_nexthop(tap)
			call("sudo ip route del default via {} dev {} table {}".format(
				next_hop, tap, self.src_to_table[ip_address], ip_address), shell=True)	
			call("sudo ip rule del from {} table {}".format(ip_address, self.src_to_table[ip_address]), shell=True)
			call("sudo ip route flush cache", shell=True)

	def per_process_rate(self, n_srcs):
		"""[onnet] `-r` of each pinger process: rate_limit, lowered so that the n_srcs processes that
		run at the same time stay within max_total_pps together."""
		rate = int(self.rate_limit)
		if self.max_total_pps and n_srcs > 0:
			rate = min(rate, int(self.max_total_pps) // n_srcs)
		return max(1, rate)   # never 0: `-r 0` means NO rate limit to the pinger

	def _problem(self, msg, **kwargs):
		self.problems.append(msg)
		print("{} ERROR IN PINGER_WRAPPER --- {}".format(int(time.time()), msg))

	def run(self, srcs, taps, dsts_sets, **kwargs):
		netguard_require('pinger + tcpdump (Pinger_Wrapper.run)')
		self.problems = []
		## [onnet] never probe a destination on the do-not-probe list
		blocklist = load_probe_blocklist()
		n_blocked = 0
		filtered = []
		for dsts in dsts_sets:
			keep, n = remove_blocklisted(dsts, blocklist)
			filtered.append(keep); n_blocked += n
		dsts_sets = filtered
		if n_blocked > 0 and kwargs.get('verb',True):
			print("Pinger_Wrapper: {} targets are on the do-not-probe list {} and are not probed".format(n_blocked, PROBE_BLOCKLIST_FN))
		## [onnet] the pinger's rate limit is per process; keep the sum of the processes within the cap
		rate = self.per_process_rate(len(srcs))
		## [onnet] acceptable use: probes carry a payload that points to a description of the measurement
		payload_arg = ""
		if PROBE_INFO_URL != "" and not CAREFUL:
			if not pinger_supports_payload():
				raise PeeringPolicyError("PEERING_PROBE_INFO_URL is set but the pinger {} has no --payload option: "
					"refusing to send probes that do not identify the measurement".format(PINGER_BIN))
			payload_arg = " -p {}".format(shlex.quote(PROBE_INFO_URL))
		## set up tpdump on all interfaces
		i = 0
		for src, tap in zip(srcs,taps):
			self.src_to_table[src] = self.custom_table_start + i
			self.setup_iptable(src, tap)
			i += 1
		os.makedirs(TMP_DIR, exist_ok=True)
		target_fn = os.path.join(TMP_DIR, 'tmp_targ_fn.txt')
		pseudo_timeout = 2
		OUR_PING_ID = 31415

		## write targets to file
		srci=0
		for src, dsts in zip(srcs,dsts_sets):
			with open(target_fn + str(srci),'w') as f:
				for targ in dsts:
					f.write(targ + "\n")
			srci += 1

		override_sleep_period = kwargs.get('sleep_period', None)

		tcpdumps = {}
		pingers = []
		try:
			if not CAREFUL:
				for pop in self.pops:
					# [onnet] kept as a child (was `... &`): after the kill we wait until it has exited, i.e.
					# until its (block-buffered) output is completely in the file, before the file is parsed
					tcpdumps[pop] = Popen("exec sudo tcpdump -i {} -n icmp > {} 2> {}".format(self.pop_to_intf[pop],
						pop_to_outfn(pop), pop_to_errfn(pop)), shell=True)
				# Let these start up
				time.sleep(5)
				for pop, p in tcpdumps.items():
					if p.poll() is not None:
						# [onnet] e.g. the tunnel of this mux is down. Replies that arrive there are not seen.
						self._problem("tcpdump on {} ({}) is not running (exit status {}): {}".format(self.pop_to_intf[pop], pop,
							p.returncode, _tail(pop_to_errfn(pop))))
				
				### Time to complete is approximately however many rate limit rounds there are		
				if override_sleep_period is None:
					n_s_per_round = np.max([np.ceil(len(dsts) / rate) + \
						pseudo_timeout for dsts in dsts_sets]) + 3
				else:
					n_s_per_round = override_sleep_period
				tstart = time.time()
				max_time_allowed = n_s_per_round * self.n_rounds
				for i in range(self.n_rounds):
					srci=0
					for src, dsts in zip(srcs,dsts_sets):
						this_target_fn = target_fn + str(srci)
						# [onnet] kept as a child (was `cat .. | pinger .. &`: exit status and output were lost)
						outfn = pinger_outfn("{}_{}".format(i, srci))
						cmd = "exec {} -s {} -r {} -i {}{} < {} > {} 2>&1".format(PINGER, src, rate, OUR_PING_ID + i,
							payload_arg, this_target_fn, outfn)
						pingers.append((src, i, outfn, Popen(cmd, shell=True)))
						srci += 1
					time.sleep(n_s_per_round)
					if time.time() - tstart > max_time_allowed:
						break
				# Wait for the last replies
				time.sleep(5)
		# [onnet] was `except: ...cleanup...; exit(0)`: a pinger failure ended the whole process with
		# status 0 and the prefixes of the round still announced. The cleanup is in `finally`; the
		# exception now propagates to the round, which withdraws.
		finally:
			## kill tcpdump
			call("sudo killall tcpdump", shell=True)
			# [onnet] killall returns at once; tcpdump writes what it still holds in its buffer when it
			# gets the signal. Parse only after every tcpdump of this run has exited.
			for pop, p in tcpdumps.items():
				try:
					p.wait(timeout=20)
				except TimeoutExpired:
					self._problem("tcpdump on {} ({}) did not exit after killall: its output may be incomplete".format(
						self.pop_to_intf[pop], pop))
				dropped = re.search("(\\d+) packets dropped by kernel", _tail(pop_to_errfn(pop), 2000))
				if dropped is not None and int(dropped.group(1)) > 0:
					self._problem("tcpdump on {} ({}): {} packets dropped by kernel".format(self.pop_to_intf[pop], pop, dropped.group(1)))
			# [onnet] what became of the pingers. The pinger exits 101 when it cannot open or bind its socket
			# (source address not on lo = the client did not announce the prefix), 2 on a bad option; it
			# prints one line per target it could not send to and still exits 0.
			for src, i, outfn, p in pingers:
				try:
					p.wait(timeout=10)
				except TimeoutExpired:
					self._problem("pinger for {} (round {}) is still running".format(src, i))
					continue
				if p.returncode != 0:
					self._problem("pinger for {} (round {}) exited with status {}: {}".format(src, i, p.returncode, _tail(outfn)))
				else:
					n_not_sent = _count_lines(outfn, "Could not send packet")
					if n_not_sent > 0:
						self._problem("pinger for {} (round {}) could not send {} probes: {}".format(src, i, n_not_sent, _tail(outfn)))
			## get rid of any iptable rules that survived
			for src, tap in zip(srcs,taps):
				self.remove_iptable(src, tap)
			call("rm -f {}*".format(target_fn), shell=True)
			call("rm -f {}*".format(os.path.join(TMP_DIR, 'pinger_out_')), shell=True)


		meas_ret = {src: {} for src in srcs}
		if CAREFUL:
			return meas_ret
		_id_to_meas_i = {OUR_PING_ID+i:i for i in range(self.n_rounds)}
		srcsdict = {src:None for src in srcs}
		dstsdict = {dst:None for dstset in dsts_sets for dst in dstset}
		# Parse all the logs
		if kwargs.get('verb',True):
			print("Parsing tcpdump logs")
		if not LOW_MEM:
			pop_jobs = [(pop,copy.deepcopy(meas_ret), copy.deepcopy(_id_to_meas_i), 
				copy.deepcopy(srcsdict), copy.deepcopy(dstsdict), ) for pop in self.pops]
			ppool = multiprocessing.Pool(processes=1)
			rets = ppool.map(parse_ping_results,  pop_jobs)
			ppool.close()
			if kwargs.get('verb', True):
				print("Combining rets from workers")
		else:
			rets = []
			for pop in self.pops:
				args = (pop, meas_ret, _id_to_meas_i, srcsdict, dstsdict, )
				rets.append(parse_ping_results(args))
		for ret in rets: # little complicated to combine
			for src in ret:
				for dst in ret[src]:
					for i,meas in enumerate(ret[src][dst]):
						for k in meas:
							if meas[k] is not None:
								try:
									meas_ret[src][dst]
								except KeyError:
									meas_ret[src][dst] = [{'pop': None, 't_start': None, 't_end': None, 'rtt': None} for _ in \
										range(self.n_rounds)]
								meas_ret[src][dst][i][k] = ret[src][dst][i][k]

		all_seen_pops = {}
		for src in meas_ret:
			for dst in meas_ret[src]:
				for meas in meas_ret[src][dst]:
					if meas['t_start'] is not None and meas['t_end'] is not None:
						_d = meas['t_end'] - meas['t_start']
						if _d < -43200:
							_d += 86400     # [onnet] tcpdump prints the time of day only: a probe sent before midnight, answered after
						if _d > 0:
							meas['rtt'] = _d
					if meas.get('endpop') is not None:
						all_seen_pops[meas['endpop']] = None
		not_seen_pops = get_difference(self.pops,all_seen_pops)
		if len(not_seen_pops) > 0:
			### indicates that there may be a problem with the mux
			if kwargs.get('verb',True):
				print("{} WARNING IN PINGER_WRAPPER --- DIDNT SEE POPS {} AT ALL".format(int(time.time()),
					not_seen_pops))

		if kwargs.get('remove_bad_meas', False):
			for src in meas_ret:
				for dst, meas in meas_ret[src].items():
					for i in reversed(range(len(meas))):
						if meas[i]['rtt'] is None:
							del meas[i]

		# call("rm {}".format(os.path.join(TMP_DIR, "tcpdumpout*")), shell=True)
		return meas_ret
	
	def simple_test(self):
		call("sudo tcpdump -i ens5 -n icmp > tmp/out.txt &", shell=True)
		time.sleep(3)
		srcs = ['172.31.37.83']
		self.src_to_table[srcs[0]] = '20010'
		self.n_rounds = 1
		taps = ['ens5']
		dst_sets = [['8.8.8.8','1.1.1.1']]
		print(self.run(srcs,taps,dst_sets))
		call("sudo killall tcpdump", shell=True)

if __name__ == "__main__":
	pw = Pinger_Wrapper(['amsterdam'],{'amsterdam': 'tap3'})
	pw.simple_test()

