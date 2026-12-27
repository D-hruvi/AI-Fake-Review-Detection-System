# Review Forensics — Chrome extension

Shows travellers **how much they can trust a hotel's reviews** on MakeMyTrip, and **what real guests actually experience**.

Individual reviews are never labelled on the page. The detector scores each review in the background, and the traveller sees only the aggregate result:

- **Reputation**: *Reliable*, *Somewhat reliable*, *Questionable*, or *Not enough reviews*, with one sentence on what it means.
- **Rating from real guests**: the star rating recomputed from reviews that look authentic. The listed average is shown struck through when the two differ.
- **What guests experience**: a short plain-English summary.
- **Guests like / Guests complain about**: the top 3 of each, every one backed by a real guest quote.

### Why it doesn't flag individual reviews
- A wrong "fake" label on a real guest's review is unfair to that guest and a liability for the product. An aggregate can absorb individual misclassifications.
- Travellers want a decision ("can I trust this rating?"), not a forensic report.
- Per-review verdicts and explanations are still available from the API (`/api/analyze_batch`) and the Flask web app for analysts and demos.

## Install (developer mode)
1. Run the backend locally (`python app.py` → `http://localhost:5001`) or deploy it to Render.
2. Open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and select this folder.
3. In Settings, enter the server URL (e.g. `https://<app>.onrender.com`) and click **Save**.
4. Open a MakeMyTrip hotel page and scroll to the reviews. A **Reputation** button appears at the bottom right.

## How reviews are found
1. **Your saved location**: if detection fails, click the toolbar icon, choose **Reviews not detected? Point to one**, then click one review card. It's remembered per site.
2. **Site adapter**: MakeMyTrip's review markup, checked on live hotel pages in Dec 2026 (`.userRvs__item` cards, `.reviewText` body, `.userRvs__rtng` rating), plus older class-name guesses (`content/scraper.js` → `ADAPTERS`). Hotel-management replies inside a card are always skipped. The panel reads pages until the trust score is clearly on one side of the cut-offs (`confident` from the server, usually 3-5 pages, at most 10), shows one verdict at the end, and marks hotels that stay near a cut-off as a close call. Reviews are keyed by text, so paging through the review list (which re-renders into the same elements) adds reviews instead of replacing them.
3. **Structural heuristic**: repeated sibling elements with review-like content.

New reviews (scrolling, "Load more", the review modal) are picked up automatically, and in-card "Read more" links are expanded first.

On other sites, click the toolbar icon, then **Check this hotel**. The script is injected on demand via `activeTab`.

## Architecture
```
content/scraper.js   find cards → extract text + rating → "point to one" picker
content/content.js   scan loop, MutationObserver, reputation panel (Shadow DOM)
background.js        API calls, per-review cache, 75s timeout for Render cold starts
popup/, options/     check / point-to-review, server URL settings
```
Privacy: only review text and star ratings are sent, and only to the server you configure.
