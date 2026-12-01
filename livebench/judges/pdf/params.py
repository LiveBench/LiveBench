"""Every tunable number of the PDF design grader, and the craft vote's prompt. Frozen: a change here is a new
PARAMS_VERSION, and scores across versions are not comparable.

Scoring (ladder.py, livebench/judges/design.py):
  discriminators:  overall = 100 * content * (W_FLOOR + W_BATTERY * battery + W_CRAFT * craft)
  anchors:         overall = 100 * content * (0.55 + 0.45 * battery)      (craft weight 0, baseline only)
"""

PARAMS_VERSION = 'v2'

# Craft verdict maps (model-perspective verdict -> value). The two maps are two WINDOWS on ONE absolute 0-1 scale,
# stitched at 0.85: "much better than the baseline" is defined to be "about as good as the showcase", and 0.95 / 1.00
# are reserved for beating the showcase. Never renormalise either window on its own: that breaks the stitch.
#
#       verdict          vs BASE   vs SHOW
#       MUCH_WORSE          0.05      0.35
#       WORSE               0.25      0.60
#       COMPARABLE          0.50      0.85     <- equals base's MUCH_BETTER
#       BETTER              0.70      0.95
#       MUCH_BETTER         0.85      1.00
TWO_RUNG_BASE = {'MUCH_WORSE': 0.05, 'WORSE': 0.25, 'COMPARABLE': 0.50,
                 'BETTER': 0.70, 'MUCH_BETTER': 0.85}
SHOW_MAP = {'MUCH_WORSE': 0.35, 'WORSE': 0.60, 'COMPARABLE': 0.85,
            'BETTER': 0.95, 'MUCH_BETTER': 1.00}
# A task with no showcase can only ask "how does this compare to the baseline", so it reports on a scale that means
# exactly that: 1.00 is "much better than the baseline", not "perfect".
ONE_RUNG_BASE = {'MUCH_WORSE': 0.05, 'WORSE': 0.25, 'COMPARABLE': 0.50,
                 'BETTER': 0.75, 'MUCH_BETTER': 1.00}

VOTES_PER_RUNG = 4          # order-balanced: the model's document first on even vote indices
JUDGE_MODEL = 'gemini-3.6-flash'   # Gemini REST model id; ladder.py calls the Gemini API directly
RENDER_DPI = 96
# Render the WHOLE document: a vote that sees a truncated document marks complete long-form work as "missing required
# sections". Documents over MAX_PAGES fall back to an even spread (first and last page always kept).
MAX_PAGES = 30

# lane weights: score = 100 * content * (W_FLOOR + W_BATTERY*battery + W_CRAFT*craft)
W_FLOOR, W_BATTERY, W_CRAFT = 0.25, 0.15, 0.60

# Anchors catch regressions rather than separate models: they ship a baseline only, and the craft weight moves to
# content and battery. The weighting lives here, never as a branch in the scorer.
ANCHOR_TASKS: tuple[str, ...] = ()   # task ids graded as anchors; the example task is a discriminator
ANCHOR_WEIGHTS = (0.55, 0.45, 0.00)   # floor, battery, craft - sums to 1.0


def weights_for(task):
    """(floor, battery, craft) for one task."""
    return ANCHOR_WEIGHTS if task in ANCHOR_TASKS else (W_FLOOR, W_BATTERY, W_CRAFT)


MIN_VOTES_PER_RUNG = 2  # one balanced A/B pair; below it a rung cannot be scored
SHOWCASE_ENABLED = True  # every discriminator ships a certified showcase

BASE_MAP = TWO_RUNG_BASE if SHOWCASE_ENABLED else ONE_RUNG_BASE


def references_for(task):
    """Which reference rungs a task ships. Anchors are baseline-only."""
    if not SHOWCASE_ENABLED:
        return ('base',)
    return ('base',) if task in ANCHOR_TASKS else ('base', 'show')


# Craft is reported on the absolute scale, unscaled: dividing by the base window's top (0.85) would claim
# showcase-beating quality from a baseline-beating result.
CRAFT_CEIL = 1.0


def scale_craft(craft):
    """Craft on the scale BASE_MAP is expressed in (identity while CRAFT_CEIL is 1.0)."""
    return None if craft is None else round(craft / CRAFT_CEIL, 4)


REF_VERSION = 'v2'  # two-rung ladder; base-only (v1) scores are not comparable


PROMPT = """You are judging two PDF documents that were both produced for the SAME request.
You see the request, then every rendered page of Document A, then every page of Document B.

Judge them the way a demanding professional recipient would judge the finished file they
were handed: Does it do what was asked? Is it complete, correct-looking, and internally
consistent? Is it well organised and genuinely useful to its reader? Does it look like a
document a competent professional would send - typography, hierarchy, layout rhythm,
purposeful color, restraint?

Do NOT reward length, decoration, or extra content the request did not ask for.
Penalise anything that would embarrass the sender: contradictions, sloppy or colliding
layout, placeholder text, clashing colors, over- or under-shooting the brief.

Answer with JSON only:
{"verdict": one of "A_MUCH_BETTER", "A_BETTER", "COMPARABLE", "B_BETTER", "B_MUCH_BETTER",
 "reason": "<one concrete sentence naming the deciding difference>"}

"COMPARABLE" means a professional would accept either without preferring one - use it when
the differences are taste, not quality.

Severity discipline. Reserve the MUCH_ grades for failures on the deciding axis:
pervasive craft breakdown, a document that is wrong or unusable for its purpose,
emptiness or overstuffing throughout. A single systematic defect on a secondary axis
moves the verdict by ONE grade, not two. Without this discipline one real defect
floors a document that is otherwise mid-pack."""
