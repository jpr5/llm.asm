GR_NOTE The numbers of guess-ahead, for shared/guess.asm (NASM) and aarch64/guess.s (GAS), and for the reference
GR_NOTE that both are tested against (tests/guess/ref.py reads this file). Every line is a macro call that either assembler reads.
GR_NOTE No quotes, no semicolons in a note.
GR_NOTE SHOWS: tokens of an outline at most (gs_show). A request has room for them beside its context.
GR_NUM GR_SHOWS,   4096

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
GR_NOTE A text is a call from the first token of what gs_show showed on (the outline of the calls), for as long as its place goes
GR_NOTE along there. In a call that place comes before all others while nothing is lost. HOLE, no tokens id, stands in the outline where a
GR_NOTE value goes: guesses end before it, and the place waits there for VALUE tokens at most until what stands behind it comes.
GR_NOTE OUTLINE: in a call, a place in the outline, found by two tokens or more, or ON or FOUND there. ENDS: behind a HOLE, that the
GR_NOTE value is over. The first time that there is an OUTLINE one, guesses are taken to be worth 2^SHOWN plain passes in this text (and in all SUREALL times as much), so that they
GR_NOTE run at once, and where the times are constants they have to be better by 2^-SUREMORE only.
GR_NUM GR_CLASSES, 11
GR_NUM GR_ON,      6
GR_NUM GR_FOUND,   7
GR_NUM GR_INSTEAD, 8
GR_NUM GR_OUTLINE, 9
GR_NUM GR_ENDS,    10
GR_NUM GR_HOLE,    0xFFFFFFFF
GR_NUM GR_VALUE,   64
GR_NUM GR_SHOWN,   1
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
GR_NUM GR_P9,      52429
GR_NUM GR_P10,     26214

GR_NOTE ---- how many: what a pass takes by its rows ----
GR_NUM GR_ROWS,    16
GR_NUM GR_AUTO,    255
GR_NUM GR_WEIGH,   2
GR_NUM GR_OLD,     64
GR_NUM GR_OLDER,   4096
GR_NUM GR_GAIN,    3
GR_NUM GR_SPARE,   8
GR_NUM GR_FIRST,   1
GR_NUM GR_SAVE,    2
GR_NOTE ROWS: of a pass at most, all requests together. AUTO: the mode in which the engine decides. A pass moves the time
GR_NOTE known for its rows by 2^-WEIGH. A plain pass is measured again after OLD passes and when a request starts, the others are
GR_NOTE forgotten after OLDER. GAIN: guesses have to be better by 2^-GAIN.
GR_NOTE SPARE, FIRST, SAVE, PROOF: a request may lose 2^-SPARE of its time and 2^-FIRST of a plain pass, of what guesses won
GR_NOTE for it 2^SAVE plain passes, and 2^-PROOF of what they are worth in its text (below). Guesses run only if that is enough for every
GR_NOTE request of the pass should all of them be wrong. Else they are looked at on paper like any others, so that a text
GR_NOTE in which the first few were wrong can still show that they pay.
GR_NUM GR_PROOF,   3
GR_NOTE What so many rows more take while nobody has measured them, of 64 for a plain pass of one request, from a chip on which they take
GR_NOTE much (Granite Rapids, 16 threads):
GR_NUM GR_C1,      28
GR_NUM GR_C2,      42
GR_NUM GR_C3,      52
GR_NUM GR_C4,      62
GR_NUM GR_C5,      73
GR_NUM GR_C6,      84
GR_NUM GR_C7,      95
GR_NUM GR_C8,      106
GR_NUM GR_C9,      113
GR_NUM GR_C10,     120
GR_NUM GR_C11,     127
GR_NUM GR_C12,     134
GR_NUM GR_C13,     141
GR_NUM GR_C14,     148
GR_NUM GR_C15,     155

GR_NOTE ---- whether they run: only while they pay in this text, on paper first ----
GR_NUM GR_FADE,    3
GR_NUM GR_GO,      0
GR_NUM GR_CLAMP,   2
GR_NOTE The guesses that a pass would take are worth the plain passes that they save, less the time that the pass takes. A request
GR_NOTE starts with worth 0. Each time 2^-FADE of its worth goes and what these ones were worth comes, whether they ran or not, at
GR_NOTE most 2^CLAMP plain passes either way. They run while the worth is a plain pass times 2^-GO or more.
GR_NOTE Where the times are constants (gs_fix) and not measurements, what guesses are worth is certain and counts for more:
GR_NOTE SURE, SUREGO and SUREGAIN instead of PROOF, GO and GAIN. And there guesses run only while all that a request has
GR_NOTE had, those on paper and those that ran, have been worth SUREALL plain passes together: a text that repeats by chance
GR_NOTE a few times gets none. Once guesses that ran have won SUREWON plain passes for a request, they have to be better by
GR_NOTE 2^-SUREMORE only: it has something to lose.
GR_NUM GR_SURE,    1
GR_NUM GR_SUREGO,  2
GR_NUM GR_SUREGAIN, 1
GR_NUM GR_SUREALL, 3
GR_NUM GR_SUREWON, 2
GR_NUM GR_SUREMORE, 2

GR_NOTE ---- the guessing layer of the model (mtp.inc), the other source of guesses: at most LMOST in a pass. With each guess it
GR_NOTE says how sure it is, the probability of its first choice of 65536. That is what it thinks: how often it is right when it is
GR_NOTE so sure, those before it being right, each text finds out by itself, for LCLASSES classes from LE1, LE2 .. on, starting at LQ0 .. .
GR_NOTE Each guess moves its class by 2^-LLEARN of the way as soon as the text has the token of its place, whether a pass
GR_NOTE checked it or not.
GR_NOTE One guess is made at a time. Checked are so many of them as give the most tokens for the time of the pass and of all that
GR_NOTE were made. The next one is made only while that would be better still with a share of NEXT, how often one behind the first
GR_NOTE is right in this text, and 2^-LMORE more: it may turn out to be a sure one. Checking any has to be better than none by 2^-LGAIN.
GR_NOTE Its time counts, 2^-LTIME of a plain pass each until it is measured.
GR_NOTE RATE: the tokens for the time with it, of 65536 for those without, moved by 2^-LRATE of the way each time. It has to be
GR_NOTE better than the guesses of the text. What a request may lose is not asked here: a few passes say how often this source is
GR_NOTE right, in any text. Where RATE falls to that of no guesses, it rests for LREST tokens and begins anew, each share halfway to
GR_NOTE where it began, its time and that of the passes that it would need unknown again: a time that was taken while the
GR_NOTE machine did something else must not last. The next rest is twice as long, up to LRESTS. Where several requests write, the times
GR_NOTE stay: each of them has its rests, and all go by the same times. ----
GR_NUM GR_LMOST,   7
GR_NUM GR_LCLASSES, 12
GR_NUM GR_LE1,     6554
GR_NUM GR_LE2,     13107
GR_NUM GR_LE3,     19661
GR_NUM GR_LE4,     26214
GR_NUM GR_LE5,     32768
GR_NUM GR_LE6,     39322
GR_NUM GR_LE7,     45875
GR_NUM GR_LE8,     52429
GR_NUM GR_LE9,     58982
GR_NUM GR_LE10,    62259
GR_NUM GR_LE11,    64881
GR_NUM GR_LQ0,     4588
GR_NUM GR_LQ1,     9830
GR_NUM GR_LQ2,     15073
GR_NUM GR_LQ3,     18350
GR_NUM GR_LQ4,     24904
GR_NUM GR_LQ5,     29491
GR_NUM GR_LQ6,     34079
GR_NUM GR_LQ7,     39322
GR_NUM GR_LQ8,     46531
GR_NUM GR_LQ9,     51773
GR_NUM GR_LQ10,    57016
GR_NUM GR_LQ11,    64225
GR_NUM GR_LNEXT,   39322
GR_NOTE The cards go by the place of a guess alone, not by how sure the layer is: LP0 .. what each starts at, and a place behind the
GR_NOTE last guess of a pass goes 2^-LDRIFT of the way to the share of the first one.
GR_NUM GR_LP0,     45875
GR_NUM GR_LP1,     26214
GR_NUM GR_LP2,     26214
GR_NUM GR_LDRIFT,  3
GR_NUM GR_LSTART,  81920
GR_NUM GR_LWAKE,   73728
GR_NUM GR_LLEARN,  4
GR_NUM GR_LMORE,   2
GR_NUM GR_LRATE,   4
GR_NUM GR_LTIME,   5
GR_NUM GR_LGAIN,   6
GR_NUM GR_LREST,   32
GR_NUM GR_LRESTS,  256
GR_NOTE KEEP: a model with a running state (gs_redo): behind each token of a pass with so many guesses or fewer there is a copy of it
GR_NUM GR_KEEP,    3
GR_NOTE COPIES: of it for all slots together. Of several requests that write at the same time each token has one but the last of a request:
GR_NOTE so none of them has more guesses than its part of these, and nothing ever runs again
GR_NUM GR_COPIES,  12
