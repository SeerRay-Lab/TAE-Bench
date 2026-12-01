# Networked-tool cache (cache/net)

`net_cache.tar.gz` holds recorded responses of the networked tools: 68 poi_search (OSM query) entries and 110 web_fetch entries, 178 in total.

Of the 191 tasks, 5 have reference paths that need network access: 4 use `poi_search` and 1 uses `web_fetch`. The tool service defaults to `TEB_NET_MODE=record`: requests already in the cache are replayed directly, and only those not in it go to the live network and are recorded. Without this cache, these 5 tasks and any network requests the model issues itself will access the external network live, and the results vary with machine and time and will not match our archived runs.

Install (from the repository root, before starting the tool service):

```bash
sha256sum release_assets/net_cache/net_cache.tar.gz   # compare against manifest.json
mkdir -p cache && tar -xzf release_assets/net_cache/net_cache.tar.gz -C cache
```

Notes:

- The tool service records only responses with status 200 that are not verification pages (CAPTCHA, JavaScript wall); all 178 entries in the snapshot satisfy this rule.
- To go completely offline, set `TEB_NET_MODE=replay`: requests not in the cache fail immediately (`REPLAY_MISS`) and never access the external network.
