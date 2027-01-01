// args.inc -- a row of an option table (args.s): the option's name, where what it says goes, what it takes
.equ AR_SET,    0       // nothing: 1 goes there
.equ AR_DO,     1       // nothing: that function is called
.equ AR_TEXT,   2       // a text: its address
.equ AR_NUM,    3       // a number
.equ AR_CTX,    4       // a number, or auto (-1)
.equ AR_NOTED,  5       // something nobody reads: 1 goes there
.equ AR_CALL,   6       // something for that function, in x0
.equ AR_NUMS,   16      // + n: 1, then n numbers
.macro  AROW    name, where, takes
        .quad   \name, \where, \takes
.endm
