| # | Question type | Bare LLM | RAG | Agent | Agent: model calls | Tokens: RAG / Agent | Latency [s]: RAG / Agent |
|---|---|---|---|---|---|---|---|
| 1 | simple lookup | ❌ | ✅ | ✅ | 2 | 2,700 / 8,130 | 1.0 / 2.2 |
| 2 | simple lookup | ❌ | ❌ | ✅ | 2 | 3,359 / 8,668 | 1.5 / 2.7 |
| 3 | simple lookup (paraphrased) | ❌ | ❌ | ✅ | 3 | 2,461 / 16,456 | 1.6 / 3.5 |
| 4 | multi-hop | ❌ | ❌ | ✅ | 3 | 2,996 / 19,198 | 3.5 / 4.2 |
| 5 | multi-hop | ❌ | ✅ | ✅ | 2 | 2,447 / 9,335 | 1.9 / 3.6 |
| 6 | multi-hop (comparison) | ❌ | ✅ | ✅ | 2 | 3,556 / 8,817 | 2.1 / 2.5 |
| 7 | exact match | ❌ | ❌ | ✅ | 2 | 2,844 / 10,753 | 1.1 / 4.9 |
| 8 | exact match | ❌ | ✅ | ⚠️ | 2 | 3,552 / 9,862 | 1.8 / 3.3 |
| 9 | aggregation | ❌ | ❌ | ✅ | 3 | 2,936 / 28,565 | 3.9 / 5.7 |
| 10 | aggregation | ❌ | ⚠️ | ✅ | 3 | 3,072 / 18,468 | 2.2 / 3.6 |
| 11 | not in the source | ✅ | ✅ | ✅ | 3 | 4,376 / 19,822 | 1.3 / 3.6 |
| 12 | not in the source (false premise) | ✅ | ✅ | ✅ | 5 | 2,320 / 36,045 | 1.3 / 6.1 |
| | **Total** (⚠️ = 0.5) | **2/12** | **6.5/12** | **11.5/12** | **32** | **36,619 / 194,119** | **23 / 46** |
