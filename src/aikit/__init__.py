"""aikit: reusable building blocks for AI consulting projects.

Modules
-------
errors         format_error(): what failed, where, and how to fix it
io             load_json_file(), save_json(), parse_json_output()
llm            LLMClient (timeout + retry with backoff), client_from_env(), extract_text()
validation     validate() with readable field errors, ok()/fail() response envelope
prompts        PromptTemplate with name + version
evals          run_repeated(), consistency(), summarize_checks(), compare_versions(), RunLog
batch          process_batch(): one failure never stops the batch; run-level errors stop it loudly
logging_setup  setup_logging(): clean console + full DEBUG log file
costs          cost_per_call(), monthly_inference_cost(), build_cost(), scenarios(), budget_runway()
"""

__version__ = "0.2.0"
