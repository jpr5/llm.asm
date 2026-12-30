GR_NOTE The numbers of guess-ahead, for shared/guess.asm (NASM) and aarch64/guess.s (GAS), and for the reference
GR_NOTE that both are tested against (tests/guess/ref.py reads this file). Every line is a macro call that either assembler reads.
GR_NOTE No quotes, no semicolons in a note.

GR_NOTE ---- finding a place to copy from ----
GR_NUM GR_GRAM,    2
GR_NUM GR_HBITS,   15
GR_NUM GR_MUL1,    0x9E3779B1
GR_NUM GR_MUL2,    0x85EBCA6B
GR_NUM GR_WALK,    8
GR_NUM GR_LONG,    32
GR_NOTE GRAM: tokens that have to be the same. HBITS: the table has 2^HBITS places, found by the last two tokens times
GR_NOTE MUL1 and MUL2. WALK: places looked at, the newest first, and the longest match is taken. LONG: no match counts for more.
GR_NOTE Without such a place: the one that guesses came from last goes along with the text, over what is different there.
GR_NOTE A token that is not the one there is looked for up to AHEAD places on and BACK places back, the nearest first, and the
GR_NOTE place goes on behind it. If it is not there either, it stands for the one there. After LOST such in a row the place is given up.
GR_NUM GR_AHEAD,   8
GR_NUM GR_BACK,    2
GR_NUM GR_LOST,    8
GR_NOTE Without that one too: the newest place of the last token alone (a second table, by that token times MUL1).

GR_NOTE ---- how often a guess is right, by the length of the match: class = the place of its highest bit, and three for a
GR_NOTE place that goes along: ON, the last token was the one there, FOUND, it was near it, INSTEAD, it stood for another ----
GR_NUM GR_CLASSES, 9
GR_NUM GR_ON,      6
GR_NUM GR_FOUND,   7
GR_NUM GR_INSTEAD, 8
GR_NUM GR_ONE,     65536
GR_NUM GR_LEARN,   3
GR_NOTE a share of 65536. A guess right or wrong moves its class by 2^-LEARN of the way, also one that no pass ran.
GR_NOTE Where each class starts:
GR_NUM GR_P0,      13107
GR_NUM GR_P1,      19661
GR_NUM GR_P2,      32768
GR_NUM GR_P3,      45875
GR_NUM GR_P4,      52429
GR_NUM GR_P5,      58982
GR_NUM GR_P6,      45875
GR_NUM GR_P7,      26214
GR_NUM GR_P8,      32768

GR_NOTE ---- how many: what a pass takes by its rows ----
GR_NUM GR_ROWS,    16
GR_NUM GR_AUTO,    255
GR_NUM GR_WEIGH,   2
GR_NUM GR_OLD,     64
GR_NUM GR_OLDER,   4096
GR_NUM GR_SLOPE,   2
GR_NUM GR_GAIN,    3
GR_NUM GR_SPARE,   8
GR_NUM GR_FIRST,   1
GR_NUM GR_SAVE,    2
GR_NOTE ROWS: of a pass at most, all requests together. AUTO: the mode in which the engine decides. A pass moves the time
GR_NOTE known for its rows by 2^-WEIGH. A plain pass is measured again after OLD passes and when a request starts, the others are
GR_NOTE forgotten after OLDER. SLOPE: a row whose time is not known is taken to cost 2^-SLOPE of a request in a plain pass. GAIN: guesses have to be better by 2^-GAIN.
GR_NOTE SPARE, FIRST, SAVE: a request may lose 2^-SPARE of its time and 2^-FIRST of a plain pass, and of what guesses won
GR_NOTE for it 2^SAVE plain passes. Guesses run only if that is enough for every request of the pass should all of them be wrong.

GR_NOTE ---- whether they run: only while they pay in this text, on paper first ----
GR_NUM GR_FADE,    3
GR_NUM GR_GO,      2
GR_NUM GR_CLAMP,   2
GR_NOTE The guesses that a pass would take are worth the plain passes that they save, less the time that the pass takes. A request
GR_NOTE starts with worth 0. Each time 2^-FADE of its worth goes and what these ones were worth comes, whether they ran or not, at
GR_NOTE most 2^CLAMP plain passes either way. They run while the worth is a plain pass times 2^-GO or more.
