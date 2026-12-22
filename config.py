import os


def netguard_require(what, level='active'):
	"""[onnet] Nothing here probes, announces or talks to BIRD unless the process is inside the dry
	run's empty network namespace, in a confirmed live run, or (level 'operator') the operator said
	so: sparse_advertisements_code/onnet/netguard.py. Fails closed when that module is not on the path."""
	try:
		from onnet import netguard as _ng
	except ImportError as e:
		raise RuntimeError("REFUSED: {}: peering_measurements needs sparse_advertisements_code/onnet/netguard.py "
			"on the Python path to decide whether the network may be touched ({})".format(what, e))
	_ng.require(what, level)


netguard_require('importing peering_measurements', 'operator')

# [onnet] Every location comes from the environment (set by sparse_advertisements_code/onnet/config.py
# from the one live-config file); the default is this checkout, never a hardcoded /home/ubuntu path.
BASE_DIRECTORY = os.environ.get("PEERING_MEASUREMENTS_BASE") or os.path.dirname(os.path.abspath(__file__))
CACHE_DIR  = os.environ.get("PEERING_MEASUREMENTS_CACHE_DIR") or os.path.join(BASE_DIRECTORY, "cache")
DATA_DIR = os.environ.get("PEERING_MEASUREMENTS_DATA_DIR") or os.path.join(BASE_DIRECTORY, "data")
TMP_DIR = os.environ.get("PEERING_MEASUREMENTS_TMP_DIR") or os.path.join(BASE_DIRECTORY, 'tmp')
FIG_DIR = os.path.join(BASE_DIRECTORY, 'figures')
# the PEERING client checkout (contains the `peering` script, certs/, prefixes.txt) and the pinger binary
PEERING_CLIENT_DIR = os.environ.get("PEERING_CLIENT_DIR") or os.path.join(BASE_DIRECTORY, "client")
PINGER_BIN = os.environ.get("PEERING_PINGER_BIN") or os.path.join(os.path.expanduser("~"), "pinger", "target", "release", "pinger")


def _env_int(name, default):
	v = os.environ.get(name)
	return int(float(v)) if v not in (None, "") else default

# private IP space -- from https://github.com/zmap/zmap/blob/master/conf/blacklist.conf
private_ips = [("0.0.0.0", 8), ("10.0.0.0", 8), ("100.64.0.0", 10), ("127.0.0.0",8), ("169.254.0.0",16),
	("172.16.0.0", 12), ("192.0.0.0", 24), ("192.0.2.0", 24), ("192.88.99.0", 24), ("192.168.0.0", 16), ("198.18.0.0", 15),
	("198.51.100.0", 24), ("203.0.113.0", 24), ("240.0.0.0",4), ("255.255.255.255", 32), ("224.0.0.0",4),
	("25.0.0.0",8)]

# AS relationships
C_TO_P = 1
P_TO_C = -1
P_TO_P = 0
S_TO_S = 5

EXCLUDE_PEERS = [6939,15169,9002,33891,9009,577,8075]


POP_TO_LOC = {
	'peering':{
		'amsterdam01': (52.359,4.933),
	}, 'vultr': {
		'vtramsterdam': (52.359,4.933),
		'vtratlanta': (33.749, -84.388),
		'vtrbangalore': (12.940, 77.782),
		'vtrchicago': (41.803,-87.710),
		'vtrdallas': (32.831,-96.641),
		'vtrdelhi': (28.674,77.099),
		'vtrfrankfurt': (50.074, 8.643),
		'vtrhonolulu': (21.354, -157.854),
		'vtrjohannesburg': (-26.181, 27.993),
		'vtrlondon' : (51.452,-.110),
		'vtrlosangelas': (34.165,-118.489),
		'vtrmadrid': (40.396,-3.678),
	 	'vtrmanchester': (53.48,-2.265),
		'vtrmelbourne': (-37.858, 145.028),
		'vtrmexico': (19.388, -99.138),
		'vtrmiami' : (25.786, -80.229),
		'vtrmumbai' : (19.101, 72.869),
		'vtrnewyork': (40.802,-73.970),
	 	'vtrosaka': (34.677,135.48),
	 	'vtrsantiago': (-33.487, -70.683),
		'vtrparis': (48.836,2.308),
		'vtrsaopaulo' : (-23.561, -46.532),
		'vtrseattle': (47.577, -122.373),
		'vtrseoul': (37.683,126.942),
		'vtrsilicon': (37.312,-121.816),
		'vtrsingapore': (1.322,103.962),
		'vtrstockholm': (59.365,17.943),
		'vtrsydney': (-33.858,151.068),
	 	'vtrtelaviv': (32.086,34.782),
		'vtrtokyo': (35.650,139.619),
		'vtrtoronto': (43.679, -79.305),
		'vtrwarsaw': (52.248,21.027),
	},
}


### You get pop->dev from client/var/mux2dev.txt
### Then run get_next_hops to get the nexthop IP addresses
POP_INTERFACE_INFO = {
	'vtramsterdam': {'dev': 'tap25', 'ip': '100.89.2.6'},
	 'vtratlanta': {'dev': 'tap24', 'ip': '100.88.2.4'},
	 'vtrbangalore': {'dev': 'tap40', 'ip': '100.104.2.36'},
	 'vtrchicago': {'dev': 'tap30', 'ip': '100.94.2.16'},
	 'vtrdallas': {'dev': 'tap35', 'ip': '100.99.2.26'},
	 'vtrdelhi': {'dev': 'tap41', 'ip': '100.105.2.38'},
	 'vtrfrankfurt': {'dev': 'tap28', 'ip': '100.92.2.12'},
	 'vtrhonolulu': {'dev': 'tap54', 'ip': '100.118.2.72'},
	 'vtrjohannesburg': {'dev': 'tap49', 'ip': '100.113.2.54'},
	 'vtrlondon': {'dev': 'tap44', 'ip': '100.108.2.44'},
	 'vtrlosangelas': {'dev': 'tap42', 'ip': '100.106.2.40'},
	 'vtrmadrid': {'dev': 'tap38', 'ip': '100.102.2.32'},
	 'vtrmanchester': {'dev': 'tap52', 'ip': '100.116.2.68'},
	 'vtrmelbourne': {'dev': 'tap47', 'ip': '100.111.2.50'},
	 'vtrmexico': {'dev': 'tap36', 'ip': '100.100.2.28'},
	 'vtrmiami': {'dev': 'tap23', 'ip': '100.87.2.2'},
	 'vtrmumbai': {'dev': 'tap45', 'ip': '100.109.2.46'},
	 'vtrnewyork': {'dev': 'tap34', 'ip': '100.98.2.24'},
	 'vtrosaka': {'dev': 'tap50', 'ip': '100.114.2.56'},
	 'vtrparis': {'dev': 'tap31', 'ip': '100.95.2.18'},
	 'vtrsantiago': {'dev': 'tap51', 'ip': '100.115.2.66'},
	 'vtrsaopaulo': {'dev': 'tap48', 'ip': '100.112.2.52'},
	 'vtrseattle': {'dev': 'tap20', 'ip': '100.84.0.39'},
	 'vtrseoul': {'dev': 'tap46', 'ip': '100.110.2.48'},
	 'vtrsilicon': {'dev': 'tap43', 'ip': '100.107.2.42'},
	 'vtrsingapore': {'dev': 'tap32', 'ip': '100.96.2.20'},
	 'vtrstockholm': {'dev': 'tap39', 'ip': '100.103.2.34'},
	 'vtrsydney': {'dev': 'tap27', 'ip': '100.91.2.10'},
	 'vtrtelaviv': {'dev': 'tap53', 'ip': '100.117.2.70'},
	 'vtrtokyo': {'dev': 'tap26', 'ip': '100.90.2.8'},
	 'vtrtoronto': {'dev': 'tap37', 'ip': '100.101.2.30'},
	 'vtrwarsaw': {'dev': 'tap33', 'ip': '100.97.2.22'}
 }

cols = ['orange','red','black','gold','magenta','firebrick','salmon','orangered','lightsalmon','sienna','lawngreen','darkseagreen','palegoldenrod',
	'darkslategray','deeppink','crimson','mediumpurple','khaki','dodgerblue','lime','black','midnightblue',
	'lightsteelblue']
markers = ['_','.','<','^','>','D','*','o']

def get_col_marker(i):
	col = cols[i % len(cols)]
	marker = markers[i // len(cols)]
	return {"c":col,"marker":marker}




CAREFUL = os.environ.get("PEERING_CAREFUL", "0") == "1"   # no BGP command, no pinger, no Atlas measurement
TIME_OFFSET = 3898022400 ## time delta between pinger pipeline datetime and actual datetime (fixed)
RFD_WAIT_TIME = _env_int("PEERING_RFD_WAIT_TIME", 60*60) # per prefix
RFD_WAIT_TIME_PER_AS = _env_int("PEERING_RFD_WAIT_TIME_PER_AS", 45*60) # per AS
# [onnet] limits and knobs of the on-Internet round (all overridable from the live config)
ROUTE_CONVERGENCE_TIME = _env_int("PEERING_ROUTE_CONVERGENCE_TIME", 30)   # sleep after the announces of one prefix
LARGE_COMMUNITIES_ALLOWED = os.environ.get("PEERING_LARGE_COMMUNITIES_ALLOWED", "0") == "1"
# how `peers at a site` become communities: 'auto' = shortest exact encoding (sparse_advertisements_code/onnet/communities.py), '2024' = the builder below as the 2024 runs used it
COMMUNITY_ENCODING = os.environ.get("PEERING_COMMUNITY_ENCODING", "2024")
# which sessions must match the intent: 'care' = only the deployment's ingresses (registered by SCULPTOR), 'exact' = every session at the site
COMMUNITY_INTENT = os.environ.get("PEERING_COMMUNITY_INTENT", "care")
IXP_MODE = os.environ.get("PEERING_IXP_MODE", "use")   # 'avoid': never announce to IXP peers
COMMUNITY_POLICY = os.environ.get("PEERING_COMMUNITY_POLICY", "besteffort")   # 'strict': refuse an intent that has no exact encoding
MAX_COMMUNITIES = _env_int("PEERING_MAX_COMMUNITIES", 20)   # `peering prefix` usage: above 20 ALL communities are filtered
PEERING_CMD_TIMEOUT = _env_int("PEERING_CMD_TIMEOUT", 120)  # seconds for one client command
PINGER_RATE_PPS = _env_int("PEERING_PINGER_RATE_PPS", 1000)
PINGER_N_ROUNDS = _env_int("PEERING_PINGER_N_ROUNDS", 30)
# [onnet] acceptable use of active probing (https://peering.ee.columbia.edu/aup/ "Active Probing Requirements")
# PINGER_RATE_PPS is the rate of ONE pinger process and one runs per source prefix at the same time:
# this caps their sum (per-process rate = min(PINGER_RATE_PPS, PINGER_MAX_TOTAL_PPS // n_prefixes)); 0 = no cap
PINGER_MAX_TOTAL_PPS = _env_int("PEERING_PINGER_MAX_TOTAL_PPS", PINGER_RATE_PPS)
# payload of every probe: a link to a page that describes the measurement. "" = no payload (as in 2024).
# Needs a pinger with -p/--payload (docs/onnet/REALBIN.md); with a pinger without it the wrapper refuses to probe.
PROBE_INFO_URL = os.environ.get("PEERING_PROBE_INFO_URL", "").strip()
# do-not-probe list: one address or CIDR prefix per line, `#` comments; a missing file is an empty list
PROBE_BLOCKLIST_FN = os.environ.get("PEERING_PROBE_BLOCKLIST") or os.path.join(DATA_DIR, "probe_blocklist.txt")
# scamper's monitor name (-M, stored in the warts file only) and the payload of its pings to the muxes
SCAMPER_MONITOR = os.environ.get("PEERING_SCAMPER_MONITOR") or "tak2154atcolumbiadotedu"
ATLAS_CREATE_MAX_WAITS = _env_int("PEERING_ATLAS_CREATE_MAX_WAITS", 2)   # bounded: was an endless 1-hour retry loop
ATLAS_CREATE_WAIT = _env_int("PEERING_ATLAS_CREATE_WAIT", 3600)
ATLAS_MAX_WAIT = _env_int("PEERING_ATLAS_MAX_WAIT", 12*60)
ATLAS_POLL = _env_int("PEERING_ATLAS_POLL", 30)
# prefixes the experiment may announce; None = the 2024 list in deployment_measure_wrapper.py
AVAILABLE_PREFIXES = [p.strip() for p in os.environ.get("PEERING_PREFIXES", "").split(",") if p.strip()] or None
# muxes to use; None = every vtr* mux whose tunnel is up
USE_MUXES = [p.strip() for p in os.environ.get("PEERING_MUXES", "").split(",") if p.strip()] or None


class PeeringCommandError(RuntimeError):
	"""A `peering` client command exited non-zero, timed out, or was refused before being run."""

class PeeringPolicyError(PeeringCommandError):
	"""We refused to run a command that the client / the acceptable-use policy would not accept."""

class AtlasUnavailable(RuntimeError):
	"""RIPE Atlas measurements could not be created after the bounded number of waits."""




