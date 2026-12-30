# Grounded RAG & Faithfulness Pipeline — VeriDoc

## 1. End-to-End Request Flow (`POST /api/v1/chat/query`)

1. **Scope & mode resolution**: validates `document_ids`, optional `retrieval_mode` (`lexical`, `vector`, `hybrid`, `hybrid_rerank`), and optional metadata filters (`categories`, `source_formats`, `languages`, `section_query`).
2. **Conversation history loading**: when `conversation_id` is supplied, loads recent non-failed turns from `query_logs` (`QueryRepository.list_by_conversation`) and trims them via `trim_history_to_budget()` (`RAG_MAX_HISTORY_TURNS=4`, `RAG_HISTORY_TOKEN_BUDGET=600`).
3. **Token-budgeted context assembly (`app/llm/context.py`)**:
   - Deduplicates retrieved chunks by `(document_id, chunk_index)` and normalized content.
   - Trims chunks to fit `RAG_CONTEXT_TOKEN_BUDGET=3000` (always retaining the top-ranked chunk when results exist).
   - Orders selected passages using `relevance_edges` (mitigating lost-in-the-middle effects) or `document_order`.
   - Passes **only** selected chunks to prompt construction, `CitationService`, and `EvidenceSufficiencyEvaluator` so dropped chunks can never be cited.
4. **Prompt construction (`app/llm/prompts.py`)**:
   - Wraps passages in `<untrusted_document_chunk ... section_title="...">` and prior turns in `<conversation_history>` with XML breakout neutralization.
   - System instructions explicitly separate directly supported facts from uncertainties, prohibit treating conversation history as citable evidence, and instruct transparent reporting of conflicting sources.
5. **Structured generation & verification**:
   - `StructuredLLMOutput` validates `status`, `answer`, `evidence_references`, `sufficiency_explanation`, and optional `supporting_facts` / `contradictions_noted`.
   - Fail-closed `CitationService` provenance checks and 7-rule `EvidenceSufficiencyEvaluator` abstention remain unchanged.
6. **Persistence & history (`GET /api/v1/chat/history`)**:
   - Migration `0007_query_log_conversation_id` adds nullable `conversation_id` and descending timestamp index on `query_logs`.
   - `GET /api/v1/chat/history` exposes paginated history with optional `conversation_id` filtering.

## 2. Faithfulness Evaluators (`app/evaluation/evaluator.py`)

- `DisabledFaithfulnessEvaluator` (default when `EVAL_FAITHFULNESS_ENABLED=false`).
- `LexicalOverlapFaithfulnessEvaluator` (`lexical-grounding-v1`): deterministic offline grounding proxy combining content-token overlap and numeric-claim overlap. Explicitly **not** a semantic entailment judge.
- `LLMFaithfulnessEvaluator` (`llm-judge:<provider>/<model>`): opt-in LLM-as-judge returning validated JSON `{"score": 0.0..1.0, "rationale": "..."}` via any `LLMProvider` (mockable in CI via `MockLLMProvider`).

## 3. Known Limitations

- Context token budgeting uses a deterministic ~4 chars/token approximation rather than model-specific tokenizers.
- Live Gemini multi-document faithfulness scores have not yet been collected in CI (automated tests mock LLM calls via `MockLLMProvider`).
- Streamlit **Ask Documents** still stores turns in `st.session_state`; backend persistence via `conversation_id` and `GET /api/v1/chat/history` is now ready for UI wiring in a future update.
