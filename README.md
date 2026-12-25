# Fine-tuning Whisper Small on Malayalam (QLoRA + Manual PyTorch Loop)

I wanted to see how `openai/whisper-small` handles a low-resource language like Malayalam and understand what happens under the hood during training, so I skipped the Hugging Face `Trainer` API and wrote the PyTorch training loop myself.

This was trained on Kaggle (free T4) using 4-bit QLoRA so the setup can also fit on a 4GB RTX 3050 laptop GPU if you adjust the batch size / LoRA configs a bit.

## Setup
- Base model: `openai/whisper-small`
- Quantization: 4-bit NF4 via `bitsandbytes` (`prepare_model_for_kbit_training`)
- LoRA config: `r=16`, targeting `q_proj` and `v_proj` (`1,769,472` trainable params)
- Data collator: Custom PyTorch collator (`DatacollectorAndMore`) padding 2D spectrograms and masking label padding tokens with `-100`
- Training loop: Manual PyTorch loop with `AdamW` (`lr=1e-3`), `torch.amp.autocast("cuda", dtype=torch.float16)`, gradient clipping (`max_norm=1.0`), `batch_size=3`, `grad_accum_step=2`, `2` epochs
- Evaluation: Batched `model.generate()` + `evaluate` WER (`jiwer`)

## Results

| Run | WER | What happened |
|---|---|---|
| Base `whisper-small` (untuned) | 301.98% | Fell back to translating Malayalam audio into English |
| After 2 epochs (1st eval) | 127.48% | Switched to Malayalam script, but got stuck in repetition loops |
| + `no_repeat_ngram_size=3`, `repetition_penalty=1.1` | 335.93% | Broke Malayalam text into random bytes/languages (``) |
| Clean greedy decode (no penalty hacks) | 109.27% | Readable phonetic Malayalam |

## Sample output (after tuning)
- Expected: `ഈ നഗരം രാജ്യത്തെ മറ്റ് നഗരങ്ങളിൽ നിന്ന് പൂർണ്ണമായും വ്യത്യസ്തമാണ് കാരണം ഇതിന് ആഫ്രിക്കൻ വാസനയേക്കാൾ അറബിവാസനയാണ് കൂടുതൽ`
- Predicted: `ഇനകരം രാജ്യത്ത് നകരങ്ങളിൽ നിന്നുന്ന് പോർന്ന് മായിയും വെയുന്ന് സ്ഥമാണ് കാരണം ഇതിന് അവിക്കുന്ന് വാസന്യയുക്കാൻ അറപ് വാസന്യാണ് കൂടുതൽ`

I know it's not perfect, this is just a prototype — more perfection requires more time and resources. Just now I have only used 2 epochs, and also native Malayalam is a bit difficult for these models, but Manglish was kinda more accurate than this!

## Things Went Wrong...
- Why `no_repeat_ngram_size=3` blew up WER: Whisper uses a byte-level tokenizer. Most Malayalam characters share the same starting UTF-8 byte tokens, so banning repeated 3-grams literally blocked valid Malayalam letters and forced the model to grab random tokens from other languages.
- Label length limit: Whisper caps target sequences at `448` tokens, and Malayalam sentences tokenize long (one hit `576`). I sliced `labels[:, :448]` to finish the run quickly, which isn't ideal because it cuts off end tokens.
- Repetition loops: `lr=1e-3` for just 2 epochs was a bit aggressive for stopping cleanly.

## Files
- `*.ipynb` — training & evaluation notebook
- `whisper-small-ml-lora-final/` — saved LoRA adapter weights
