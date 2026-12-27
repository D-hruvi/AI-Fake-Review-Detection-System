# Review Forensics — Chrome extension

Shows travellers **how much they can trust a hotel's reviews** on MakeMyTrip, and **what real guests actually experience**.

Individual reviews are never labelled on the page. The detector scores each review in the background, and the traveller sees only the aggregate result:

- **Review trust**: *Mostly trustworthy*, *Partly trustworthy*, *Hard to trust*, or *Not enough reviews*, with the share of analysed reviews that passed the checks. That share describes the sample; it is not a confidence score.
- **Charts**: passed / unclear / suspicious split, the website's rating next to the average of the reviews that passed, the stars given in those reviews, and unhappy vs happy guests per topic (one shared scale). Plain HTML bars with every value written out; no chart library.
- **Is this property worth booking?**: a rule-based answer from those reviews' rating and topic patterns, with reasons for and against. Hotels whose reviews are hard to trust never get a positive answer.
- **Compare hotels**: save up to 4 hotels and see them side by side: review trust, booking advice, ratings, main complaint and the traveller's priority topics. No overall winner is declared. The list, including each hotel's page address, stays in the browser.
- **Ask the hotel before booking**: up to 3 questions based on repeated complaints and on priorities the reviews don't cover, with a copy button.
- **What matters most to you?**: topics the traveller picks (cleanliness, safety, ...) move to the top with their main complaint shown. The choice is saved in the browser and never sent anywhere.
- **What guests say**: each topic is marked Positive, Mixed, Concern or Few mentions (under 3 guests with an opinion), with guest counts, the site's own category score, and quotes with their star rating. We don't show an "analysed" score per category because reviews carry only one overall rating.
- **Authenticity breakdown**: hotel-level counts of likely genuine / needs verification / potentially manipulated, and the reasons.

### Why it doesn't flag individual reviews
- A wrong "fake" label on a real guest's review is unfair to that guest and a liability for the product. An aggregate can absorb individual misclassifications.
- Travellers want a decision ("can I trust this rating?"), not a forensic report.
- Per-review verdicts and explanations are still available from the API (`/api/analyze_batch`) and the Flask web app for analysts and demos.

## Install (developer mode)
1. Run the backend locally (`python app.py` → `http://localhost:5001`) or deploy it to Render.
2. Open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and select this folder.
3. In Settings, enter the server URL (e.g. `https://<app>.onrender.com`) and click **Save**.
4. Open a MakeMyTrip hotel page and scroll to the reviews. A **Reviews** button appears at the bottom right.

## How reviews are found
1. **Your saved location**: if detection fails, click the toolbar icon, choose **Reviews not detected? Point to one**, then click one review card. It's remembered per site.
2. **Site adapter**: MakeMyTrip's review markup, checked on live hotel pages in Dec 2026 (`.userRvs__item` cards, `.reviewText` body, `.userRvs__rtng` rating), plus older class-name guesses (`content/scraper.js` → `ADAPTERS`). Hotel-management replies inside a card are always skipped, and so are star-only ratings, which the site fills with "This review does not contain any comments". The default order puts written reviews first, so reading stops at the first page without any. The panel reads pages until the trust score is clearly on one side of the cut-offs (`confident` from the server, usually 3-5 pages, at most 10), shows one verdict at the end, and marks hotels that stay near a cut-off as a close call. Reviews are keyed by text, so paging through the review list (which re-renders into the same elements) adds reviews instead of replacing them.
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
Privacy: only the hotel name, review text and star ratings are sent, and only to the server you configure. Priorities and saved hotels stay in the browser.
