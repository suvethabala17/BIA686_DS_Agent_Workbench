# Third-Party Notices

## business-science/ai-data-science-team

- Project: AI Data Science Team, https://github.com/business-science/ai-data-science-team
- Author: Matt Dancho (Business Science) and contributors
- License: MIT

BIA686 DS Agent Workbench uses this project as a **design reference only** (cloned locally into `reference/`, which
is gitignored). As of Phase 0, **no code has been copied** from it. Patterns we learned from it are described in
`docs/REFERENCE_NOTES.md`.

If any code from it is ever copied or adapted, the file containing that code must keep the notice below. The file
must also be listed here.

Files containing copied or adapted code: *(none)*

```
MIT License

Copyright (c) 2024 ai-data-science-team authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Web dashboard assets (`ui/web/vendor/`, bundled so the dashboard works offline)

| File | Project | License |
|---|---|---|
| `plotly.min.js` | Plotly.js, copied from the installed `plotly` Python package | MIT |
| `marked.min.js` | marked 12.0.2 (https://github.com/markedjs/marked) | MIT |
| `highlight.min.js` | highlight.js 11.9.0 (https://highlightjs.org) | BSD-3-Clause |
| `fonts/inter.woff2` | Inter variable (via @fontsource-variable/inter) | SIL Open Font License 1.1 |
| `fonts/jetbrains-mono.woff2` | JetBrains Mono variable (via @fontsource-variable/jetbrains-mono) | SIL Open Font License 1.1 |

No code from these projects was modified. Each keeps its own license header inside the file where it has one.
