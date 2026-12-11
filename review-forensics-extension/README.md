# Review Forensics — Chrome extension

Flags likely fake / AI-generated reviews on MakeMyTrip hotel pages and summarises what **genuine** guests say.

## What it does
- **Per-review badge**: `✓ Likely genuine`, `? Mixed signals`, `⚠ Likely fake` (with fake-risk %). Click a badge to see the two expert scores and the top reasons. Likely fakes get a dashed red outline.
- **Summary panel** (bottom-right): trust score, genuine/mixed/fake split, rating recomputed from genuine reviews only, a plain-English verdict, and an aspect breakdown (cleanliness, staff, location…) with real guest quotes.
- **Hide likely fakes** toggle.
- **Picks up new reviews automatically** when you click "Load more", open the "All reviews" modal or scroll.

## Install (developer mode)
1. Start the backend: `cd backend && pip install -r requirements.txt && python app.py` (serves on `http://localhost:5001`).
2. Open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and select this folder.
3. The Settings page opens. Keep `http://localhost:5001`, or enter your Render URL (`https://<app>.onrender.com`).
4. Open any MakeMyTrip hotel page (`/hotels/hotel-details/?hotelId=...`) and scroll to the reviews. The panel appears and the badges fill in.

Works on Chrome, Edge, Brave and other Chromium browsers.

## How reviews are found
MakeMyTrip's markup changes often, so the scraper tries three strategies in order:
1. **Your taught selector**: click the toolbar icon, choose **Pick a review**, then click one review card. The selector is saved per site (manage it in Settings).
2. **Site adapter**: known MakeMyTrip class-name patterns (`content/scraper.js` → `ADAPTERS`).
3. **Structural heuristic**: repeated sibling elements with review-like content (dates, a 1–5 rating, prose, no prices).

Before analysis it clicks in-card "Read more" expanders (never links that navigate away), because truncated text weakens the model's signal.

**Other sites:** on any page, click the toolbar icon, then **Scan reviews on this page**. The script is injected on demand via `activeTab`, with no broad site permissions.

## Architecture
```
content/scraper.js   find cards → extract text + rating → picker mode
content/content.js   scan loop, MutationObserver, badges + panel (Shadow DOM, isolated from site CSS)
background.js        all API calls (bypasses page CORS/CSP), per-review SHA-1 result cache, 75s timeout for cold starts
popup/, options/     status/scan/pick, API URL + behaviour settings
```
Privacy: only review text and star ratings are sent, and only to the API URL you configure. Nothing is stored server-side.

## Publishing to the Chrome Web Store
Zip this folder's contents. The store requires a privacy policy (review text is sent to your server), and the API must be HTTPS. Add your deployed origin to `host_permissions` in `manifest.json` instead of relying on the optional permission prompt.
