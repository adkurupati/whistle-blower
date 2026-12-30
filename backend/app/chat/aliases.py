"""
Curated names people use, mapped to canonical ones. Data only.

Nicknames can map to several players on purpose ("JB" is Brown or Brunson):
the resolver narrows by who played in the game and asks if that isn't enough.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TeamNames:
    nickname: str      # how the L2M feed writes it, e.g. "Celtics"
    tricode: str
    aliases: tuple[str, ...] = ()


# Keyed by NBA team id (teams.id). Tests check this against nba_api.
TEAMS: dict[int, TeamNames] = {
    1610612737: TeamNames("Hawks", "ATL", ("atlanta",)),
    1610612738: TeamNames("Celtics", "BOS", ("boston", "celts", "cs")),
    1610612739: TeamNames("Cavaliers", "CLE", ("cleveland", "cavs")),
    1610612740: TeamNames("Pelicans", "NOP", ("new orleans", "pels", "nola", "no")),
    1610612741: TeamNames("Bulls", "CHI", ("chicago",)),
    1610612742: TeamNames("Mavericks", "DAL", ("dallas", "mavs")),
    1610612743: TeamNames("Nuggets", "DEN", ("denver", "nugs")),
    1610612744: TeamNames("Warriors", "GSW", ("golden state", "dubs", "gs")),
    1610612745: TeamNames("Rockets", "HOU", ("houston",)),
    1610612746: TeamNames("Clippers", "LAC", ("clips", "clipps", "la", "los angeles")),
    1610612747: TeamNames("Lakers", "LAL", ("lake show", "la", "los angeles")),
    1610612748: TeamNames("Heat", "MIA", ("miami",)),
    1610612749: TeamNames("Bucks", "MIL", ("milwaukee",)),
    1610612750: TeamNames("Timberwolves", "MIN", ("minnesota", "wolves", "twolves", "t wolves")),
    1610612751: TeamNames("Nets", "BKN", ("brooklyn", "brk")),
    1610612752: TeamNames("Knicks", "NYK", ("new york", "ny", "knicks", "knickerbockers")),
    1610612753: TeamNames("Magic", "ORL", ("orlando",)),
    1610612754: TeamNames("Pacers", "IND", ("indiana",)),
    1610612755: TeamNames("76ers", "PHI", ("philadelphia", "philly", "sixers")),
    1610612756: TeamNames("Suns", "PHX", ("phoenix", "pho")),
    1610612757: TeamNames("Trail Blazers", "POR", ("portland", "blazers")),
    1610612758: TeamNames("Kings", "SAC", ("sacramento",)),
    1610612759: TeamNames("Spurs", "SAS", ("san antonio", "sa")),
    1610612760: TeamNames("Thunder", "OKC", ("oklahoma city", "oklahoma")),
    1610612761: TeamNames("Raptors", "TOR", ("toronto", "raps")),
    1610612762: TeamNames("Jazz", "UTA", ("utah",)),
    1610612763: TeamNames("Grizzlies", "MEM", ("memphis", "grizz")),
    1610612764: TeamNames("Wizards", "WAS", ("washington", "wiz")),
    1610612765: TeamNames("Pistons", "DET", ("detroit",)),
    1610612766: TeamNames("Hornets", "CHA", ("charlotte",)),
}

# Folded nickname -> canonical names. First and last names already match on
# their own, so only list what doesn't.
PLAYER_NICKNAMES: dict[str, tuple[str, ...]] = {
    "jt": ("Jayson Tatum",),
    "jb": ("Jaylen Brown", "Jalen Brunson"),
    "bam": ("Bam Adebayo",),
    "bron": ("LeBron James",),
    "lbj": ("LeBron James",),
    "king james": ("LeBron James",),
    "ad": ("Anthony Davis",),
    "the brow": ("Anthony Davis",),
    "steph": ("Stephen Curry",),
    "chef curry": ("Stephen Curry",),
    "kd": ("Kevin Durant",),
    "sga": ("Shai Gilgeous-Alexander",),
    "ant": ("Anthony Edwards",),
    "ant man": ("Anthony Edwards",),
    "wemby": ("Victor Wembanyama",),
    "greek freak": ("Giannis Antetokounmpo",),
    "joker": ("Nikola Jokić",),
    "dame": ("Damian Lillard",),
    "cp3": ("Chris Paul",),
    "pg": ("Paul George",),
    "pg13": ("Paul George",),
    "book": ("Devin Booker",),
    "kat": ("Karl-Anthony Towns",),
    "dray": ("Draymond Green",),
    "spida": ("Donovan Mitchell",),
    "hali": ("Tyrese Haliburton",),
    "jdub": ("Jalen Williams",),
    "j dub": ("Jalen Williams",),
    "jwill": ("Jalen Williams", "Jaylin Williams"),
    "russ": ("Russell Westbrook",),
    "brodie": ("Russell Westbrook",),
    "the beard": ("James Harden",),
    "rj": ("RJ Barrett",),
    "og": ("OG Anunoby",),
    "kp": ("Kristaps Porziņģis",),
    "jjj": ("Jaren Jackson Jr.",),
    "mpj": ("Michael Porter Jr.",),
    "kcp": ("Kentavious Caldwell-Pope",),
    "naw": ("Nickeil Alexander-Walker",),
    "dlo": ("D'Angelo Russell",),
    "d lo": ("D'Angelo Russell",),
    "ayo": ("Ayo Dosunmu",),
    "scoot": ("Scoot Henderson",),
}


@dataclass(frozen=True)
class CallFamily:
    """A kind of violation a fan would name. `matches` runs against
    l2m_calls.call_type; keyword-based because the feed's full list of type
    strings isn't documented anywhere."""

    key: str
    label: str                  # reads after "a"/"an": "a travel"
    matches: str
    phrases: tuple[str, ...]    # folded

    @property
    def is_foul(self) -> bool:
        return self.matches.startswith(("^foul", "foul"))


CALL_FAMILIES: tuple[CallFamily, ...] = (
    CallFamily("traveling", "travel", r"travel",
               ("travel", "traveling", "travelling", "travelled", "traveled",
                "walk", "walked", "walking", "extra step", "too many steps",
                "up and down", "gather step")),
    CallFamily("palming", "carry", r"palm|carry",
               ("carry", "carried", "carrying", "palm", "palming", "palmed")),
    CallFamily("double_dribble", "double dribble", r"double dribble|discontinue",
               ("double dribble", "double dribbled", "double dribbling",
                "discontinue dribble", "discontinued dribble")),
    CallFamily("shooting_foul", "shooting foul", r"^foul: shooting",
               ("shooting foul", "fouled on the shot", "foul on the shot", "and one")),
    CallFamily("offensive_foul", "offensive foul", r"^foul: (?:offensive|charg)",
               ("offensive foul", "charge", "charging", "push off", "pushed off",
                "pushing off", "moving screen", "illegal screen", "moving pick")),
    CallFamily("loose_ball_foul", "loose ball foul", r"^foul: loose ball",
               ("loose ball foul", "over the back")),
    CallFamily("technical", "technical foul", r"^foul: .*technical",
               ("technical", "technical foul", "tech")),
    CallFamily("flagrant", "flagrant foul", r"^foul: .*flagrant",
               ("flagrant", "flagrant foul")),
    CallFamily("clear_path", "clear path foul", r"^foul: .*clear path",
               ("clear path", "clear path foul")),
    CallFamily("take_foul", "take foul", r"^foul: .*take",
               ("take foul", "transition take foul")),
    CallFamily("defensive_three", "defensive three-second violation",
               r"^foul: defens\w+ 3",
               ("defensive 3 seconds", "defensive three seconds", "defensive 3",
                "defensive three", "defensive three second violation", "illegal defense")),
    CallFamily("offensive_three", "three-second violation", r"^turnover: 3 second",
               ("offensive 3 seconds", "offensive three seconds")),
    CallFamily("three_seconds", "three-second violation", r"\b3 second",
               ("3 seconds", "three seconds", "3 second violation",
                "three second violation", "3 in the key", "three in the key")),
    CallFamily("five_seconds", "five-second violation", r"\b5 second",
               ("5 seconds", "five seconds", "5 second violation", "five second violation")),
    CallFamily("eight_seconds", "eight-second violation", r"\b8 second",
               ("8 seconds", "eight seconds", "8 second violation", "eight second violation")),
    CallFamily("shot_clock", "shot clock violation", r"24 second|shot clock",
               ("shot clock", "shot clock violation", "24 second violation", "24 seconds")),
    CallFamily("out_of_bounds", "out-of-bounds call", r"out[ -]of[ -]bounds",
               ("out of bounds", "stepped out", "stepped out of bounds",
                "off of", "out on", "foot on the line")),
    CallFamily("goaltending", "goaltend", r"goaltend|interference",
               ("goaltend", "goaltending", "goaltended", "goal tending",
                "basket interference")),
    CallFamily("backcourt", "backcourt violation", r"back\s*court",
               ("backcourt", "back court", "over and back", "backcourt violation")),
    CallFamily("kicked_ball", "kicked ball", r"kick",
               ("kicked ball", "kick ball", "kicked it")),
    CallFamily("lane", "lane violation", r"\blane\b",
               ("lane violation",)),
    CallFamily("jump_ball", "jump ball", r"jump ball|held ball",
               ("jump ball", "held ball", "tie up")),
    CallFamily("foul", "foul", r"^foul\b(?!: defens\w* 3)",
               ("foul", "fouled", "fouling", "personal foul", "hacked", "hack",
                "blocking foul", "block", "reach in", "reached in", "contact",
                "got hit", "hit", "pushed", "push", "shoved", "slapped", "grabbed",
                "held", "holding")),
)
FAMILY_BY_KEY = {f.key: f for f in CALL_FAMILIES}

# "Was that a bad call?" names no violation; answer with whatever was reviewed.
GENERIC_CALL_PHRASES = {
    "call", "bad call", "missed call", "no call", "non call", "blown call",
    "violation", "play", "the call", "review", "whistle", "turnover", "any",
}


def family_matches(family: CallFamily, call_type: str) -> bool:
    return re.search(family.matches, call_type.strip().lower()) is not None
