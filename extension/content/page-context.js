/**
 * UnFake — Page Context (read-only)
 *
 * Injected on demand, and only on trusted news sites. Reads the article's own metadata (address,
 * headline, publication time) and whether the current selection is inside the article body, so the
 * backend can tell "this text is from a published article". No cookies, no page HTML, no network.
 */
globalThis.UnFakePageContext = globalThis.UnFakePageContext || (() => {
  const clean = (value, max) => String(value || '').replace(/[\u0000-\u001f\u007f]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, max);
  const meta = (selector) => {
    const node = document.querySelector(selector);
    return node ? (node.getAttribute('content') || '') : '';
  };
  // Parts of a news page that are not the article itself.
  const NOT_ARTICLE = 'aside, nav, footer, header, form, [class*="comment"], [id*="comment"], [class*="related"], ' +
    '[class*="recommend"], [class*="sidebar"], [class*="share"], [class*="trending"]';

  function isArticlePage() {
    const ogType = meta('meta[property="og:type"]').toLowerCase();
    const published = meta('meta[property="article:published_time"]') || document.querySelector('article time[datetime]');
    return ogType === 'article' || Boolean(published) || Boolean(document.querySelector('[itemprop="articleBody"]'));
  }

  function selectionInArticle() {
    const selection = window.getSelection();
    if (!selection || selection.rangeCount === 0 || selection.isCollapsed || !isArticlePage()) return false;
    const container = selection.getRangeAt(0).commonAncestorContainer;
    const element = container.nodeType === 1 ? container : container.parentElement;
    if (!element || element.closest(NOT_ARTICLE)) return false;
    return Boolean(element.closest('article, [itemprop="articleBody"], .article-body, main'));
  }

  function publishedTime() {
    const value = meta('meta[property="article:published_time"]') ||
      (document.querySelector('article time[datetime]') || {getAttribute: () => ''}).getAttribute('datetime');
    return clean(value, 40);
  }

  return {
    collect() {
      const canonical = document.querySelector('link[rel="canonical"]');
      return {
        url: clean((canonical && canonical.href) || location.href, 2048),
        title: clean(meta('meta[property="og:title"]') || document.title, 500),
        site_name: clean(meta('meta[property="og:site_name"]'), 120),
        published_time: publishedTime(),
        selection_in_article: selectionInArticle(),
      };
    },
  };
})();
