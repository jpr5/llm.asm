# Changelog entries

Your branch's lines for the changelog go into a file of its own here,
`BRANCH.md`, not into `CHANGELOG.md`.  CI refuses a pull request that edits
`CHANGELOG.md`.

```
## Added
- **What somebody who runs TIE can do now,** in a sentence or two ([docs](docs/USAGE.md)).

## Upgrade notes
- What to look at before upgrading.
```

The headings are `Upgrade notes`, `Security`, `Added`, `Changed`, `Faster`,
`Fixed` and `Building`; take the ones that you need.  Write links as from
`CHANGELOG.md`.

- `python3 scripts/changelog.py check main` looks at your file and your branch.
- `python3 scripts/changelog.py show` prints the next version's entry.
- `python3 scripts/changelog.py fold v1.2.3 "May 1, 2027"` makes that entry in
  `CHANGELOG.md` at a release and deletes the files here.
