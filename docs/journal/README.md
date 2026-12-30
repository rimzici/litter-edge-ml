# Journal Archive & Rotation Policy

To keep [../JOURNAL.md](../JOURNAL.md) fast to scan and free of context bloat:

- Keep **`docs/JOURNAL.md`** at **`<= 300` lines** covering the current active milestone only.
- When `docs/JOURNAL.md` exceeds `300` lines, move older completed milestone entries into `docs/journal/<YYYY-MM>_<milestone>.md` and add a brief link below.
- Verify compliance anytime with:

```bash
python3 scripts/repo_hygiene.py --check
```

## Archived Milestones

*(None rotated yet — `docs/JOURNAL.md` is currently well under 300 lines.)*
