
# Cache Test Latency

<img src="console_screenshot.png" alt="Console screenshot" width="900">

## Conclusion

This experiment verifies that Anthropic prompt caching is active for the Claude Haiku 4.5 provider integration.

The first request used a repeated static context large enough to pass Haiku 4.5's minimum cacheable prompt size. The response reported `cache_creation=5116`, which means Anthropic wrote 5116 input tokens into the ephemeral prompt cache. The first request had a latency of about `2.12s`.

The next two requests reused the exact same cached prefix. Both responses reported `cache_read=5116`, meaning the same 5116-token prefix was read from cache instead of being processed as fresh input again. Latency dropped to about `0.87s` and `0.80s`.

The observed latency improvement was roughly:

```text
2.12s -> 0.87s  (~59% faster)
2.12s -> 0.80s  (~62% faster)
```

This confirms the expected behavior:

- first repeated long prompt: cache write
- later identical prompts: cache reads
- lower latency on cache hits
- cache metrics visible through `cache_creation_input_tokens` and `cache_read_input_tokens`

The `prompt=3` value in the repeated calls is expected. With Anthropic prompt caching, `input_tokens` represents only fresh uncached input after the cache breakpoint, while the cached prefix is reported separately through `cache_read_input_tokens`.
