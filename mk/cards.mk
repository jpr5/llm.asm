# Which model has run on which card is one table, server/internal/cards/cards.tsv.
#   ci-tree-cards     no program and no check has a list of its own beside it (tests/cards_list_test.py), and tie start offers no card that it doesn't have
#   test-cards        every published file started on every card, without one: the engines do what the table says (scripts/test_cards.py): x86-64 Linux
#   test-cards-tie    tie build and the server take every published file for the row that the engines are held to: any machine with Go, no GPU
.PHONY: ci-tree-cards test-cards test-cards-tie
ci-tree-cards:
	$(PYTHON) scripts/gpu/cards.py --check
	$(PYTHON) -B tests/cards_list_test.py --self-test
	$(PYTHON) -B scripts/test_cards.py --table
test-cards:
	$(PYTHON) -B scripts/test_cards.py
test-cards-tie:
	$(PYTHON) -B scripts/test_cards_tie.py
