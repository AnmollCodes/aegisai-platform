# Phase 8.7.2 Open Items & Future Roadmap

## 1. Documented Limitations Carried Forward

1. **500 MB Upload Memory Behavior:**
   - Status: `TARGET ONLY`.
   - Reason: Full 500 MB production-scale streaming stress test was not executed in local unit environments. Verified bounded streaming chunking up to 10 MB in automated test suites.
2. **Strix Automated Security Assessment:**
   - Status: `NOT EXECUTED`.
   - Reason: External Strix staging environment was unavailable during local vertical slice execution.
3. **Training API Smoke Benchmarks:**
   - Status: `LOCAL BASELINE ONLY`.
   - Reason: In-memory mock/local SQLite measurements (18.9 ms POST, 16.1 ms GET) establish fast request routing, but high-concurrency PostgreSQL load tests remain scheduled for Phase 8.7.6 / 8.7R.

---

## 2. Upstream Roadmap & Next Phases

- **Phase 8.7.2R:** Training Job API Adversarial Security, State Integrity, and Contract Audit.
- **Phase 8.7.3:** Checkpoint & Training Artifact Management API Vertical Slice.
- **Phase 8.7.4:** Cancellation, Runtime Interruption, and Worker Operations API Slice.
- **Phase 8.7.5:** OpenAPI Schema Consolidation, Client SDK, and Integration Testing.
- **Phase 8.7.6:** Full Live End-to-End Orchestrated Training Pipeline.
- **Phase 8.7R:** Final API Security Audit & Production Gate Verification.
