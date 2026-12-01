/** Client-side normalization and triage. Vocabulary is generated from Python rules. */
(() => {
  const rules = globalThis.UnFakeRules;
  const find = (name, text, flags = 'i') => new RegExp(rules[name], flags).exec(text);
  const strip = (text) => {
    text = text.trim();
    const pairs = [['"', '"'], ["'", "'"], ['[', ']'], ['(', ')']];
    return pairs.some(([a,b]) => text.length >= 2 && text.startsWith(a) && text.endsWith(b)) ? text.slice(1,-1).trim() : text;
  };
  function normalize(raw) {
    let text = String(raw || '').normalize('NFC');
    const noise = /^(?:(?:like|reply|share|see more|see less)|\d+\s*(?:h|hr|hrs|min|mins)\s*(?:ago)?|\[?\d{1,2}:\d{2}\s*(?:am|pm)?\]?)$/i;
    text = text.split(/\r?\n/).filter(line => !noise.test(line.trim())).join('\n');
    text = text.replace(/[“”„«»]/g, '"').replace(/[‘’`‚]/g, "'").replace(/\s+/g, ' ').trim();
    text = strip(text).replace(/^(?:[-*•]|\d+[.)])\s+(?=\S)/, '');
    text = text.replace(new RegExp(rules.BROADCAST_PREFIXES_REGEX, 'i'), '').trim();
    text = text.replace(new RegExp(rules.DATELINE_REGEX), '').trim();
    return strip(text).replace(/\?{2,}/g, '?').replace(/!{2,}/g, '!').replace(/\.{4,}/g, '...').trim();
  }
  function triage(text) {
    text = text.trim();
    const words = text.split(/\s+/).filter(Boolean);
    const result = (is_verifiable, category, reason) => ({is_verifiable, category, reason});
    const idiom = find('STATUS_IDIOM_PATTERN', text);
    const statusText = text.replace(new RegExp(rules.STATUS_IDIOM_PATTERN, 'ig'), ' ');
    const status = find('STATUS_PREDICATES_PATTERN', statusText);
    const entity = find('NAMED_ENTITIES_PATTERN', text) || find('ACRONYM_ENTITIES_PATTERN', text, '');
    const metric = find('METRICS_PATTERN', text);
    const action = find('VERIFIABLE_PREDICATES_PATTERN', text);
    const time = find('TEMPORAL_PATTERN', text);
    const nonStatusText = statusText.replace(new RegExp(rules.STATUS_PREDICATES_PATTERN, 'ig'), ' ');
    const personName = status ? find('PERSON_NAME_PATTERN', nonStatusText, '') : null;
    const personAnchor = entity || personName;
    const short = words.length === 3 && /\b(?:is|are|was|were|ay)\b/i.test(text) && !idiom;
    const shortStatus = Boolean(status && personAnchor);
    if (words.length < 4 && !short && !shortStatus) return result(false, 'TOO_SHORT', 'Text is too short to form a verifiable factual assertion.');
    const casual = find('CASUAL_SLANG_PATTERN', text);
    if ((casual || idiom) && !metric && !time && !action && !(status && personAnchor) && !(entity && !idiom)) {
      return result(false, 'CASUAL_COMMENTARY', 'Text contains informal commentary or slang without factual anchors.');
    }
    let starter = find('QUESTION_STARTERS_PATTERN', text);
    // An uppercase acronym such as "WHO" is an organization, not the word "who".
    if (starter && starter[0].length > 1 && starter[0] === starter[0].toUpperCase()) starter = null;
    if (find('AUXILIARY_QUESTION_PATTERN', text) && !/[.!]$/.test(text)) {
      return result(false, 'QUESTION', 'Text is phrased as a question rather than a factual assertion.');
    }
    if (text.endsWith('?') || ((starter || find('EMBEDDED_QUESTION_PATTERN', text)) && !action)) {
      return result(false, 'QUESTION', 'Text is phrased as a question rather than a factual assertion.');
    }
    const opinion = find('OPINION_MARKERS_PATTERN', text);
    const opinions = [...text.matchAll(new RegExp(rules.OPINION_MARKERS_PATTERN, 'ig'))];
    const qualified = opinion && /^(?:i\s+think|i\s+believe|sa\s+tingin\s+ko|naniniwala\s+ako)$/i.test(opinion[0]) && action && entity && (time || metric) && opinions.length === 1;
    if (opinion && !qualified) return result(false, 'OPINION', 'Text expresses a personal opinion or value judgment.');
    const statusAnchor = Boolean(status && personAnchor);
    const anchors = [entity, metric, time, action, statusAnchor].filter(Boolean).length;
    if ((find('ATTRIBUTION_MARKERS_PATTERN', text) || qualified) && anchors) {
      return result(true, 'UNCERTAIN_BORDERLINE', 'Claim contains an attributed, qualified or reported assertion.');
    }
    if (anchors || short || shortStatus) return result(true, 'FACTUAL_ASSERTION', 'Verifiable factual indicators were found.');
    if (words.length >= 5) return result(true, 'UNCERTAIN_BORDERLINE', 'Declarative statement; proceeding as a borderline claim.');
    return result(false, 'OPINION', 'Text does not contain sufficient verifiable factual indicators.');
  }
  globalThis.UnFakeClaims = {normalize, triage};
})();
