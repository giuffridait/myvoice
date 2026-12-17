# laura-voice: fine-tuning a small LLM on my own writing style
 
A private, end-to-end pipeline that teaches an open-source language model to write emails the way I do. It covers 22 years of my own sent emails, cleaning and anonymising them, generating synthetic instructions, LoRA fine-tuning on a free GPU, and running the result locally with Ollama.
 
Everything runs on free tooling (Google Colab T4, open-weight models), and **no email ever leaves my own Drive or laptop**: no external APIs are used for data processing.
 
---
 
## Before / after
 
Same prompt, *"write a note cancelling plans on saturday"*, given to both models in Ollama:
 
**Base model (Qwen3-4B-Instruct):**
> Sure! Here's a polite and concise note you can use to cancel plans for Saturday:
>
> **Subject:** Sorry, Can't Make It This Saturday
> Hi [Name], I hope you're doing well! I'm sorry I can't make it this Saturday as I have a commitment that's come up unexpectedly. I really value our plans and would love to catch up soon…
> Best regards, [Your Name]
>
> Feel free to personalize it…
 
**Fine-tuned on my emails:**
> hey there,
> i'm sorry but i'm going out with a friend this sat. so i wont be around.
> have a nice day!
 
| | Base | Fine-tuned |
|---|---|---|
| Assistant preamble ("Sure! Here's…") | yes | no |
| Length | ~70 words | ~25 words |
| Register | formal, templated | casual, lowercase, abbreviations |
| Sign-off | "Best regards" | "have a nice day!" |
 
The fine-tuned model drops the "AI assistant" behaviour entirely and picks up concrete habits from my writing.
 
---
 
## Pipeline
 
```
Gmail "Sent" (7,094 emails)
  │  01_explore / 02_build_dataset
  ▼
Clean emails (3,387)
  │  03_clean: signatures, PII scrub
  ▼
Clean & anonymised (3,375)
  │  04_backtranslate: synthetic instructions, name removal
  ▼
Instruction → email pairs  ──►  train (~3,040) / test (~340, held out)
  │  05_finetune: QLoRA on Qwen3-4B-Instruct
  ▼
LoRA adapter  ──►  merged + 4-bit GGUF (2.5 GB)  ──►  Ollama on a MacBook
```
 
| Notebook | Reads | Writes |
|---|---|---|
| `01_explore.ipynb` | `Sent.mbox` | nothing (documents the findings behind each cleaning rule) |
| `02_build_dataset.ipynb` | `Sent.mbox` | `emails_clean.jsonl` |
| `03_clean.ipynb` | `emails_clean.jsonl` | `emails_clean_v2.jsonl`, `emails_clean_v3.jsonl` |
| `04_backtranslate.ipynb` | `emails_clean_v3.jsonl` | `pairs_v1.jsonl` → `pairs_v2.jsonl`, `train.jsonl`, `test.jsonl` |
| `05_finetune.ipynb` | `train.jsonl`, `test.jsonl` | LoRA adapter, GGUF |
 
Each notebook reads one file and writes one file, so any stage can be re-run without the ones before it. Datasets are versioned (v1 → v2 → v3) rather than overwritten.
 
---
 
## 1. Data: from mailbox to clean text
 
**Source:** Google Takeout export of my Gmail *Sent* label (7,094 emails, 2004–2026).
 
Each rule came from looking at the data first, not from guessing:
 
| Step | Rule | Why |
|---|---|---|
| Plain text only | take the `text/plain` part of each multipart email | HTML adds markup noise |
| Quoted replies | cut at the first `wrote:`, `>`, `-----Original Message`, `From:`, `Forwarded message` | ~50% of emails contained other people's text |
| Junk | drop Gmail delivery-failure notices | not written by me |
| Length | ≥ 20 words | one-liners teach nothing, and they break language detection |
| Language | English only (`langdetect`, fixed seed) | the archive also had Portuguese, Italian and German |
| AI era | before 2023 only | to exclude anything I might have drafted with AI help |
| Signatures | cut at underscore separator lines | Outlook-style signature blocks (phone, address, logo) in ~13% of emails |
 
**A lesson along the way:** short texts were misclassified as Welsh, Somali or Norwegian. Filtering by length *before* language detection fixed almost all of these errors.
 
**Most common lines as a noise detector:** counting the most frequent lines across all emails surfaced boilerplate (signatures, quote headers, disclaimers), because noise repeats and real writing doesn't.
 
## 2. Privacy and anonymisation
 
- **Regex scrub:** email addresses, phone numbers and URLs are replaced with `[EMAIL]`, `[PHONE]`, `[URL]`, and verified at 0 remaining matches.
- **Named-entity recognition (spaCy):** people's names are replaced with `[NAME]` in both instructions and emails, except my own sign-off. Names in instructions dropped from 1,659 to 3.
- **Local-only processing:** instructions were generated with an open model running in Colab rather than a cloud API, so no personal emails were sent to third parties.
- **Nothing published:** the dataset, adapter and model weights are not in this repository. Only the code and methodology are.
 
## 3. Synthetic instructions (back-translation)
 
Fine-tuning needs *(instruction → response)* pairs, but emails come without the request that prompted them. A small instruct model (**Qwen2.5-3B-Instruct**) reads each email and writes the instruction that could have produced it:
 
> 📝 *Write a short email to a close friend cancelling Friday plans because of work, and suggest meeting next weekend instead.*
 
The key design choice in the prompt: **describe *what* to write, never *how*.** If instructions said "write casually", the model would learn to follow style descriptions instead of absorbing the style from the examples. The prompt also forbids names and asks for second person ("your mother"), under 30 words.
 
Engineering details: the generation loop is **resumable** (append mode, `flush()` per line, skip finished IDs), because a Colab disconnect would otherwise lose hours of work. Inputs are truncated to 2,000 characters after one very long email caused a 27 GB out-of-memory error.
 
## 4. Fine-tuning
 
| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen3-4B-Instruct-2507` (instruct, non-thinking) |
| Method | QLoRA (4-bit base, LoRA adapters) via Unsloth |
| LoRA | r = 32, alpha = 32, all attention and MLP projections |
| Training | 1 epoch, effective batch size 8, lr 2e-4, max length 2,048 tokens |
| Loss | on responses only (`train_on_responses_only`), so the model is graded on my words, not on the instructions |
| Hardware | free Colab T4 (15 GB) |
| Export | merged, quantized `q4_k_m` GGUF (2.5 GB) for Ollama |
 
One epoch is deliberate: more passes risk memorising individual emails instead of learning general style.
 
## 5. Evaluation
 
**Status: in progress.** Planned comparisons on the held-out test set:
 
| Metric | Base Qwen | Base + RAG examples | Fine-tuned |
|---|---|---|---|
| Blind human test: "which one did I write?" | | | |
| LLM-as-judge style win rate (order-swapped) | | | |
| Avg. sentence length (mine: _) | | | |
| Memorised 8-word sequences from training data | | | |
 
The RAG baseline (retrieving similar past emails as few-shot examples, with no training) tests whether fine-tuning was actually needed for this task.
 
## Findings and limitations
 
- **Style transfer works for generation.** The model writes new emails in a recognisably different, more personal register than the base model.
- **It lost the ability to rewrite.** Asked to "make this nicer", it returns the input almost unchanged. The training data only covered *generating* emails, never *transforming* text, so the model narrowed toward that single task.
- **Style, not facts.** It fills in plausible but invented details ("going out with a friend"). It learned how I write, not what I know.
- **Era skew.** Most training emails are from 2006–2014, so the model may reflect my older writing more than my current style.
 
## Next steps
 
- [ ] Run the evaluation table above
- [ ] Train a recent-years-only variant and compare it with the all-years model
- [ ] Add rewriting pairs (generic draft → my email) to restore editing ability
- [ ] Preference tuning (DPO): my email preferred over a base-model email, to push further away from generic AI tone
 
## Reproducibility notes
 
- **Dependency fix (Dec 2026):** Colab's preinstalled `mslk`/`torchao` builds didn't match `torch 2.14+cu130`, which broke `import unsloth` with `mslk.so could not load`. Fixed by reinstalling the cu130 builds and restarting the session:
  ```
  pip install --force-reinstall --no-deps torchao mslk --index-url https://download.pytorch.org/whl/cu130
  ```
- **Fixed seeds** for language detection, the train/test split and training.
- **Disk:** export the GGUF to Colab's local disk first, then copy only the final file to Drive. The intermediate files exceed a free Drive.
 
## Running it locally
 
```bash
ollama create laura-voice -f Modelfile
ollama run laura-voice
```
 
## What I learned
 
Most of the work was data, not modelling: about 80% of the effort went into understanding and cleaning a messy real-world corpus. The modelling choices that mattered most were product decisions: which register to target, what to exclude for privacy, and how to tell whether "it sounds like me" is actually true.
 
