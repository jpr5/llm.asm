package main

// Turns between clients that stand behind others. A client's name (sender.turn) has the proxies in front of it that only a
// range names: "10.0.9.9 > 203.0.113.7". What 10.0.9.9 says of its clients is its word alone, so what they take counts as its, too, and is
// shared out level by level: first between those that connect, then between the clients of each. Whoever makes up clients shares
// his own part among them. A name without proxies is a level alone.

import "strings"

const within = " > "

// levels of a name: "a > b" is "a" and "a > b".
func levels(who string) []string {
	var out []string
	for at := 0; ; {
		i := strings.Index(who[at:], within)
		if i < 0 {
			return append(out, who)
		}
		out = append(out, who[:at+i])
		at += i + len(within)
	}
}

// parted: the two names' first levels that differ; of one name twice, or where one is in front of the other, the last ones.
func parted(a, b string) (string, string) {
	la, lb := levels(a), levels(b)
	i := 0
	for i < len(la)-1 && i < len(lb)-1 && la[i] == lb[i] {
		i++
	}
	return la[i], lb[i]
}

// makesRoom is which of the requests of whos, the newest last, has to go so that who gets a place, or -1: one of whoever has the
// most, if that is at least two more than who has: then both are closer afterwards. has is what a level has.
func makesRoom(has func(string) int, who string, whos []string) int {
	best, out := -1, 0
	for i, w := range whos {
		mine, his := parted(who, w)
		if has(his) < has(mine)+2 {
			continue
		}
		at := len(levels(his)) // where the two part: the further out, the sooner
		if best >= 0 && at == out {
			old, new := parted(whos[best], w)
			if has(new) < has(old) {
				continue
			}
		}
		if best < 0 || at <= out {
			best, out = i, at
		}
	}
	return best
}

// counts is what clients hold, with what those in front of them hold together.
type counts map[string]int64

func (c counts) add(who string, n int64) {
	for _, l := range levels(who) {
		if c[l] += n; c[l] == 0 {
			delete(c, l)
		}
	}
}

// fits: n more, at most one for a client. A proxy with all that it says are its clients gets three quarters of what
// there is, one behind it three quarters of that, and each at least what one client may have: so there is room for somebody who
// doesn't stand behind it, wherever one client can't have all of it.
func (c counts) fits(who string, n, one, all int64) bool {
	for _, l := range levels(who) {
		all = max(all/4*3, one)
		if l == who {
			all = one
		}
		if c[l]+n > all {
			return false
		}
	}
	return true
}
