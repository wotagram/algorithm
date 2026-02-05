# Wotagram Feed Algorithm

The core ranking engine for **Wotagram**, designed to handle high-concurrency discovery feeds (10k+ concurrent users). This library implements a time-decayed gravity algorithm with personalized affinity boosting.

## Features

- **Gravity-Based Ranking**: Prioritizes fresh and high-engagement content.
- **Personalized Affinity**: Real-time in-memory boosting for "Oshimen" (favorite idols).
- **Zero External Dependencies**: Pure Go implementation for maximum performance and low latency.
- **Production Ready**: Built for the _Wotagram Mantiri_ backend ecosystem.

## Installation

```bash
go get [github.com/wotagram/algorithm](https://github.com/wotagram/algorithm)
```
