package chatform

import (
	"errors"
	"testing"

	"llm-asm/server/internal/jinja"
)

// A template that stays within what one run may take, but not all of them together, isn't run to the end with every form.
func TestFindEnds(t *testing.T) {
	const slow = "{% for a in range(3) %}{% for b in range(100000) %}{% if b %}{% endif %}{% endfor %}{% endfor %}"
	p, err := jinja.Parse(slow)
	if err != nil {
		t.Fatal(err)
	}
	b := &jinja.Budget{Steps: allSteps, Memory: allMemory}
	if _, err := p.Render(nil, Date, b); err != nil {
		t.Fatalf("one run: %v", err)
	}
	if n := allSteps / (allSteps - b.Steps); n < 1 || n > 3 {
		t.Fatalf("%d runs fit: the test says nothing", n)
	}
	tpl := "{% if messages|length > 0 %}" + slow + "{% endif %}{{ messages[0].content }}"
	_, err = Find("llama", tpl, "")
	var l *jinja.Limit
	if m, e := Find("llama", "{{ messages[0].content }}", ""); e != nil || m.Difference == "" {
		t.Fatalf("without the loop: %+v, %v", m, e)
	}
	if !errors.As(err, &l) {
		t.Errorf("%v, and not a limit", err)
	}
}
