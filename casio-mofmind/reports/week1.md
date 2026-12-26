# Week 1: data and feature store

> The project was built in one continuous effort; these weekly notes group the work by the blueprint's
> weeks. No mentor gate check took place.

**Done:** resumable downloads; vectorised 160-household x 50-day timelines; replay shards; triplet mining
(about 70% of negatives share sex and age band); NumPy maths prototypes; schema validation; privacy tests.

**Numbers:** see `week1.json`. Category dtypes cut event-table memory from about 29 MB to 7 MB.

**Issues:** a shard schema was inferred as null from its first row (fixed with an explicit schema); the replay
iterator looped forever when households were fewer than the batch size (fixed, covered by tests).
