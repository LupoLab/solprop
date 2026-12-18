Until solprop 1.0, a results file opens only in the minor release series that wrote it.
This release takes output schema 4 and refuses a file written by 0.4.x or earlier, naming
the series that wrote it; read such a file with that version, for example
`uv run --no-project --with "solprop==0.4.0" python plot.py`. A record that lacks an entry,
or holds an unknown one, is refused instead of being read with defaults. Recipes follow the
same rule: a recipe of another format is refused and not upgraded, and the changelog says
what to edit. The format is still 1, so this alone changes no recipe.
`solprop.recipe.document.upgrade` is removed, and `Resumability.recipe` is `"other"` where
it was `"newer"` (ADR-083).
