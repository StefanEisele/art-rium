"""Existential Echoes — AR video for creAtIva Vol. 11, built on MiniMax H3 (cloud, 2K, 9:16).

Story chain: S1, T1-2, S2, T2-3, ... S10.
S = loop clip, first_frame == last_frame == image N (animates and returns to the original).
T = transition, first_frame = image N, last_frame = image N+1.
Every seam therefore lands exactly on an original image.
"""

SERIES_IDS = [
    "89da00e2-3b7c-46b3-ae0c-459fa3bf4edb",  # 01 The Leap
    "d1489032-c40f-4e71-a3dd-801d4aa42492",  # 02 Diffusion
    "01ef344c-c17a-48cc-a0f8-2b571677dc97",  # 03 The Multitude
    "202988cf-1179-4a2e-b1ac-0851ab471f00",  # 04 Resignation
    "17450a2c-4e3b-4cec-8e26-4c70dd3b613a",  # 05 Composition
    "0a831868-6d33-4497-9b4f-8a07de9fe7b8",  # 06 Suspension
    "d8c77a84-04c6-4705-87a4-537c95918985",  # 07 One Decision Apart
    "438dcf62-57d3-4cc3-8fb8-9156d7acf382",  # 08 The Column
    "bec70640-d8e1-41eb-a0db-7c7652e1fcc8",  # 09 Shelter
    "88af15fc-5533-4f13-a979-5c771f78fc3b",  # 10 Aftermath
]

TITLES = ["The Leap", "Diffusion", "The Multitude", "Resignation", "Composition",
          "Suspension", "One Decision Apart", "The Column", "Shelter", "Aftermath"]

LOOP_SECONDS = 5        # 5 s ≈ 124 frames, the bottom of H3's trained range
TRANSITION_SECONDS = 6

LOOPS = [
    # 01 The Leap
    "The tangle of orange bodies hangs at the top of the leap, every arm and leg stretching a little "
    "further outward and drawing back in one shared breath, as if the jump keeps deciding which way to go. "
    "The white cloth at the centre billows in a draught that never stops, and the faint shadow on the floor "
    "sways beneath them. The camera holds still.\n"
    "Audio: heavy cotton rustling and slow breathing, close and dry in an empty studio.",
    # 02 Diffusion
    "The vast orange dress keeps spilling outward over the desert, its folds rippling down from the woman's "
    "shoulders and creeping across the cracked ground in long waves of cloth. Fine red dust lifts off the hem "
    "and drifts across the plain while she stands motionless at the peak. The camera holds still.\n"
    "Audio: wind dragging heavy fabric over sand and gravel, wide and open under an empty sky.",
    # 03 The Multitude
    "The rows of orange-clad figures hover in the blue air, each body swaying on its own small orbit as if "
    "hanging from invisible threads, the whole grid breathing in and out together. Their clothes stir in a "
    "high wind, and loose dust skitters across the dark ground below. The camera holds still.\n"
    "Audio: a crowd of fabric rustling in high wind, open air with a faint low hum.",
    # 04 Resignation
    "The long orange cloth hanging from the ceiling sways and sheds its threads onto the wet floor, the loose "
    "strands curling and trembling in a draught that runs down the corridor. The seated boys stay leaning "
    "against the wall, only their chests rising and falling, while the round lamps overhead flicker faintly. "
    "The camera holds still.\n"
    "Audio: water dripping onto concrete and a ventilation hum, echoing down a long narrow hall.",
    # 05 Composition
    "The floating crowd above sways as one mass, bodies drifting a little up and down like a held breath, "
    "while the lone figure in between stands still with his clothes stirring in the wind. Below, the gathered "
    "crowd shifts its weight from foot to foot, small movements rippling through the rows. "
    "The camera holds still.\n"
    "Audio: wind over an open field and the shuffle of many bare feet on dry earth, wide and open.",
    # 06 Suspension
    "The hanging orange drapes keep dripping, thick drops stretching from their torn hems and falling into the "
    "dark puddles below, the fabric swaying heavily as it sheds its weight. The lone man stands motionless "
    "beneath them while specks of light glitter on the wet ground. The camera holds still.\n"
    "Audio: heavy drops striking shallow water and creaking cloth, muffled in a vast foggy space.",
    # 07 One Decision Apart
    "The seated man above and the standing man below breathe in the same rhythm, their shirts lifting and "
    "falling together, while behind them the row of orange-clad men sways a little out of step. The wooden "
    "block under the seated man trembles as if it might give way. The camera holds still.\n"
    "Audio: quiet breathing and the creak of the wooden block, close and dry in a bare concrete hall.",
    # 08 The Column
    "The red fabric column under the man's bare feet keeps tightening and stretching, its fibres pulling taut "
    "toward the torn star on the floor and lifting him a hair higher with every breath. His open shirt stirs "
    "in a cold draught while the frayed ends on the concrete twitch outward. The camera holds still.\n"
    "Audio: fabric straining and creaking under weight, close and resonant in an empty concrete room.",
    # 09 Shelter
    "The giant man's chest rises and falls inside the oversized rust-coloured coat, the worn fabric creaking "
    "with each breath, while the woman sitting within its shadow keeps her eyes fixed forward. Wind tugs at "
    "the coat's frayed hem and rolls small grit across the pale gravel. The camera holds still.\n"
    "Audio: deep breathing and stiff fabric shifting, wind over open gravel, dry and wide.",
    # 10 Aftermath
    "The orange stain keeps spreading across the concrete floor, thin runnels creeping outward along the "
    "cracks and seams while the fluorescent panels above buzz and flicker. The seated figure stays motionless "
    "on the low rail at the centre, his back to us. The camera holds still.\n"
    "Audio: the electrical hum of fluorescent lights and a thin trickle of liquid, echoing in a vast empty hall.",
]

TRANSITIONS = [
    # 01 -> 02
    "The tangle of orange limbs unravels into long ribbons of cloth that pour downward and spread across a "
    "floor that cracks open into red desert. The ribbons pile up and rise into one towering orange dress, and "
    "a single woman stands at its peak beneath a deep blue evening sky over the empty plain.\n"
    "Audio: cloth ripping and unspooling, wind dragging fabric across sand, widening into open air.",
    # 02 -> 03
    "The towering dress tears loose from the ground and its folds split into dozens of separate pieces that "
    "lift into the sky. Each piece fills out into a person in orange clothes, and they hang in neat rows "
    "across a teal-blue sky above a strip of dark earth.\n"
    "Audio: fabric tearing in the wind and a rising flutter of cloth, wide and open.",
    # 03 -> 04
    "The rows of floating figures drop and their orange clothes stream ahead of them like paint running down "
    "a wall, while the blue sky closes in into two pale walls. The streams of orange hang from the ceiling of "
    "a long narrow corridor lit by round lamps, where boys sit slumped against the wall in a line.\n"
    "Audio: a rush of falling cloth and running liquid, narrowing into the echo of a long hall.",
    # 04 -> 05
    "The corridor's walls fold outward and fall flat like opened doors, and the seated boys stand up and "
    "multiply into a dense crowd on open ground. Half of the crowd rises into the air and hangs as a block "
    "above, with one man standing alone between the two groups under a deep blue sky.\n"
    "Audio: walls slamming flat and many feet shuffling on dry earth, opening into wide air.",
    # 05 -> 06
    "The floating block of people stretches downward, their orange clothes lengthening into long torn drapes "
    "that hang from the sky, while the crowd on the ground sinks into the earth. One dark figure remains "
    "standing on the wet red ground beneath the hanging drapes, which drip into shallow puddles in a teal mist.\n"
    "Audio: cloth stretching and creaking, heavy drops hitting water, muffled in fog.",
    # 06 -> 07
    "The dripping drapes collapse and gather into men in rust-orange shirts who line up in a row, and the fog "
    "clears into a bare pale concrete hall. The lone dark figure steps to the front as a man in an orange "
    "shirt, while a second version of him sits on a wooden block floating directly above his head.\n"
    "Audio: wet fabric slapping onto concrete and footsteps in a bare hall, close and echoing.",
    # 07 -> 08
    "The seated man above sinks down into the standing man until they are one body, and the wooden block "
    "melts into a column of red fabric that grows beneath his feet. He rises barefoot on top of the narrow red "
    "column, shirt open, its torn ends spreading in a star across the floor of an empty blue-grey room.\n"
    "Audio: wood creaking and fabric stretching taut, close and resonant in an empty room.",
    # 08 -> 09
    "The red fabric column thickens and wraps upward around the standing man, swelling into an enormous worn "
    "rust-brown coat as his body grows to fill the frame. A huge man with a dirt-streaked face stands in the "
    "coat on an open field of grey gravel, and inside the coat's opening sits a smaller woman, barefoot, "
    "holding her knees.\n"
    "Audio: fabric swelling and stiff cloth creaking, opening into wind over gravel.",
    # 09 -> 10
    "The giant coat sheds its rust colour, which pours onto the ground and spreads across the gravel as a wide "
    "orange stain, while the sky above hardens into a ceiling of fluorescent panels. Only one small figure "
    "remains, sitting with his back to us on a low rail in the middle of a vast stained concrete hall.\n"
    "Audio: liquid pouring and spreading under the growing buzz of fluorescent lights in a vast empty hall.",
]


def chain():
    """[(key, title, first_id, last_id, seconds, prompt)] in story order."""
    out = []
    for n in range(10):
        out.append((f"S{n + 1:02d}", f"EE {n + 1:02d} {TITLES[n]} (loop)",
                    SERIES_IDS[n], SERIES_IDS[n], LOOP_SECONDS, LOOPS[n]))
        if n < 9:
            out.append((f"T{n + 1:02d}-{n + 2:02d}", f"EE {n + 1:02d}→{n + 2:02d} {TITLES[n]} → {TITLES[n + 1]}",
                        SERIES_IDS[n], SERIES_IDS[n + 1], TRANSITION_SECONDS, TRANSITIONS[n]))
    return out
