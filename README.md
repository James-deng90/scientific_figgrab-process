# figgrab

A tiny command-line tool that takes a high-resolution figure URL from a paper
website and saves both the image and its key metadata (first author, journal,
year, DOI, figure number) — so the file is named in a way you can search
later.

## What it does

1. You give it the URL of a figure image (the one your browser shows when you
   right-click → "Open image in new tab").
2. It extracts the DOI from the URL or the paper page.
3. It queries [CrossRef](https://api.crossref.org/) for clean metadata.
4. It downloads the image (with a proper Referer header to bypass hotlinking
   protection on most publishers).
5. It saves the image as
   `<FirstAuthorLastName>_<Year>_<JournalAbbrev>_fig<N>.<ext>`
   plus a `.json` sidecar with all metadata.

Example:
```
Smith_2023_Nature_fig2.jpg
Smith_2023_Nature_fig2.jpg.json
```

## Setup

You need Python 3.9+ and one library:

```bash
pip install requests
```

That's it. No accounts, no API keys.

## Usage

### Basic

Right-click the figure on the paper page → **"Open image in new tab"** →
copy the URL → run:

```bash
python figgrab.py "https://www.nature.com/articles/s41586-023-06792-0/figures/2"
```

The image and its `.json` sidecar will be saved into `./library/`.

### Choose a different output folder

```bash
python figgrab.py "<url>" --out ~/Documents/PaperFigures
```

### Override figure number

If the URL doesn't expose the figure number (rare, but happens), pass it:

```bash
python figgrab.py "<url>" --fig 3
```

## What URLs work

**Best:** Direct image URLs (the one in the address bar after "Open image in
new tab"). Examples:

- `https://www.nature.com/articles/s41586-023-06792-0/figures/2`
- `https://www.science.org/cms/10.1126/science.adk5897/.../images/large/...f1.jpg`
- `https://ars.els-cdn.com/content/image/1-s2.0-S00.../gr1_lrg.jpg`
- `https://journals.plos.org/plosone/article/figure/image?id=10.1371/.../g001`
- `https://onlinelibrary.wiley.com/cms/asset/.../ele.14123-fig-0001-l.jpg`

**Also OK:** A paper page URL — the tool will fetch the page and look for a
DOI in its `<meta>` tags or anywhere in the HTML. It will tell you it can't
download the image directly though; you should give it the figure URL.

**Limitation:** Some publishers (notably Wiley and Elsevier) put the DOI
nowhere in the figure URL. In those cases, give the tool the **paper page
URL** instead — it'll fetch the page and grab the DOI from there. Future
versions can do this transparently.

## What's saved

For each image:

- `Author_Year_Journal_figN.jpg` — the image itself
- `Author_Year_Journal_figN.jpg.json` — all metadata, e.g.:

```json
{
  "source_image_url": "https://www.nature.com/articles/.../figures/2",
  "doi": "10.1038/s41586-023-06792-0",
  "title": "...",
  "first_author": "Smith",
  "all_authors": ["Alice Smith", "Bob Jones", ...],
  "year": 2023,
  "journal": "Nature",
  "fig_number": 2,
  "paper_url": "https://doi.org/10.1038/..."
}
```

These JSON files are what your future processing pipeline (CLIP embeddings,
color extraction, tagging, SQLite import) will read.

## Known limitations / TODO

- If the URL is a paper page (not a figure), the tool currently won't try to
  list the figures and pick one for you. Right-click the figure → open in new
  tab → use that URL.
- Wiley / Elsevier figure URLs don't contain the DOI. If CrossRef returns
  nothing, give the tool the paper page URL instead.
- The high-res "upgrade" rules (low-res → high-res URL rewriting) cover PLOS,
  Wiley, and Elsevier. Add more in `upgrade_to_highres()` as you encounter
  them.
- Journal name → abbreviation map is in `JOURNAL_ABBREV`. Add the journals
  you care about most.

## Tip: use it like a clipboard tool

On macOS / Linux you can chain it with `pbpaste` / `xclip` so you don't even
have to paste:

```bash
# macOS
python figgrab.py "$(pbpaste)"

# Linux
python figgrab.py "$(xclip -o -selection clipboard)"
```

Make a shell alias and it becomes a one-keystroke save.
