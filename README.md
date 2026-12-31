## NOVA 1.8 — API-key-free Web Search (FreeSerp integration runtime-verified)

- Replaced the DuckDuckGo HTML adapter with the FreeSerp JSON web-search endpoint. The tested request flow uses Python's standard library and does not require an API key.
- Normalizes result titles, HTTP(S) URLs, and optional snippets; filters invalid URLs and duplicate results; handles HTTP, network, and malformed-JSON errors.
- `main_chat_18.py` supports `検索して：キーワード` and displays up to five search results with titles, snippets, and source URLs. Ordinary chat continues to use the existing NOVA 1.7 character generator when `data/model_1_7.json` exists.
- User verification in Codespaces: `python -m unittest test_web_search_18.py` passed; direct `search_web('Pythonとは')` returned Japanese results; `python main_chat_18.py` successfully displayed five results for `検索して：Pythonとは` and returned to the input prompt.
- Search results are external information and should be checked at their source. NOVA currently retrieves and displays results; it does not independently verify claims or synthesize a reliable answer from multiple pages.
- FreeSerp availability, response format, and usage limits may change.
- Commits: FreeSerp adapter `fde7c71229a5f642d79e7cc507657135bf4da0aa`, tests `dc5ef477e55a132854157afca110c612829871a0`, README `9681fc4a9d2597c6af8190da45048350052d5b29`.

## NOVA 1.7 — Multi-task generation experiment (implementation committed; user tests pending)

- Added `dialogue_corpus_17.py` with 40 Japanese examples spanning conversation, short writing, summarization, idea generation, and simple questions.
- Added `train_chat_17.py` with a 24-character context and 48 hidden units, saving separately to `data/model_1_7.json`.
- Added `main_chat_17.py` for interactive prompts such as `要約して：...`, `文章を作って：...`, and `アイデアを出して：...`.
- Added `test_chat_17.py` for corpus coverage, prompt construction, reply extraction, and training/generation smoke tests.
- Run: `git pull --rebase origin main`, `python -m unittest test_chat_17.py`, `python train_chat_17.py`, then `python main_chat_17.py`.
- The longer context lets the small model use more of the prompt near the generation boundary than NOVA 1.6. This is still a tiny character-level model trained on 40 examples; it does not provide reliable semantic understanding or general-purpose AI capability. User-side tests and training are pending.

## NOVA 1.6 — Dialogue-style chat prototype (implementation committed; user tests pending)

- Added `dialogue_corpus_16.py` with 40 short Japanese user/NOVA exchanges.
- Added `train_chat_16.py` (context size 6, hidden size 24, 12 epochs), saving separately to `data/model_1_6.json`.
- Added `main_chat_16.py` for a turn-based terminal chat prototype and `test_chat_16.py` for corpus, prompt, reply extraction, and training/generation checks.
- Run: `git pull --rebase origin main`, `python -m unittest test_chat_16.py`, `python train_chat_16.py`, then `python main_chat_16.py`.
- This is a small character-level dialogue-continuation experiment. It does not yet understand arbitrary questions or reliably use earlier conversation turns; malformed replies are possible.

## NOVA 1.5 — User verification completed; sampling experiment (2026-12-27)

- User ran the NOVA 1.5 unit tests and training script successfully; the trained model was saved as `data/model_1_5.json`.
- User confirmed interactive generation with these samples:
  - `こんにちは` → `こんにちは！今日はいい天気だね。`
  - `ねこ` → `ねこは窓辺から外の景色を見ている。`
  - `今日は` → `今日は昨日より少し先まで進められた。`
  - `プログラミング` → `プログラミングを少しずつ学んでいこう。`
- A follow-up sampling experiment at temperature 1.2 produced three greetings: two distinct readable continuations (`こんにちは！今日はいい天気だね。`, `こんにちは。新しいことを勉強したよ。`) and one malformed continuation. This is a small qualitative sample, not a controlled quality evaluation.
- Temperature changes sampling diversity, not the model's language understanding. The experiment does not establish general Japanese comprehension.

## NOVA 1.5 — Expanded-context generation (user tests and training verified; implementation committed)

- Added `neural_text_corpus_15.py`, extending the 150-sentence NOVA 1.3 corpus with 40 additional Japanese sentences (190 total).
- Added `train_text_15.py` with a six-character context, 48 hidden units, 30 epochs, and a separate model file: `data/model_1_5.json`.
- Added `main_generate_15.py`, retaining top-k=8 and the existing repetition penalties.
- Added `test_neural_text_15.py` for corpus size, probability normalization, six-character context, training, save/load, and generation.
- Run: `git pull --rebase origin main`, `python -m unittest test_neural_text_15.py`, `python train_text_15.py`, then `python main_generate_15.py`.
- NOVA 1.3 and 1.4 model files are preserved. The longer context and larger hidden layer are experiments; they may help use more local context but do not guarantee better Japanese or semantic understanding.

## NOVA 1.2 — Immediate-repeat-aware generation (implementation committed; user tests pending)

- Added an optional immediate-character repeat penalty to the shared neural generator. It reduces the probability of generating the exact same character twice in a row and renormalizes the probability distribution.
- Existing NOVA 1.0 and 1.1 generation behavior remains unchanged by default because the new parameter defaults to 1.0 (no penalty).
- Added `train_text_12.py` using the 100-sentence corpus, a four-character context, 32 hidden units, and 25 epochs. It saves separately to `data/model_1_2.json`.
- Added `main_generate_12.py` with a repeat penalty of 0.5 and `test_neural_text_12.py` for penalty, validation, training, save/load, and generation checks.
- Run: `python -m unittest test_neural_text_12.py`, then `python train_text_12.py`, then `python main_generate_12.py`.
- User-side tests and training are pending. The repeat penalty only discourages immediate identical-character repeats; it does not fix grammar or add semantic understanding.

## NOVA 1.1 — Expanded-context neural generator (runtime verification completed, 2026-12-26)

- User ran `python -m unittest test_neural_text_11.py`; all 3 tests passed (`Ran 3 tests in 0.005s`, `OK`).
- Training completed on 100 sentences with a 290-character vocabulary, four-character context, 24 hidden units, and 20 epochs.
- Loss decreased from 4.9651 (epoch 1) to 0.6675 (epoch 20); model saved to `data/model_1_1.json`.
- User tested `main_generate_11.py` with four starting phrases:
  - `こんに` → `こんにちは！今日も一日おつかれさい。`
  - `ねこ` → `ねこはとてもかわいいね。`
  - `今日は` → `今日は昨日より少し先まで進められた。`
  - `プログラミング` → `プログラミングは試しながら善えると安そかね。`
- Several samples were readable, while the programming sample contained character errors. These examples confirm interactive generation, not general Japanese understanding or consistently natural output.


- Added `neural_text_corpus.py` with 40 additional Japanese training sentences, extending the existing 60-sentence corpus to 100 sentences.
- Added `train_text_11.py` using the existing neural network with a four-character context, 24 hidden units, and 20 training epochs. The model is saved separately as `data/model_1_1.json`; NOVA 1.0 remains unchanged.
- Added `main_generate_11.py` for interactive generation and `test_neural_text_11.py` for corpus, four-character-context, training, save/load, and seed checks.
- Run: `python -m unittest test_neural_text_11.py`, then `python train_text_11.py`, then `python main_generate_11.py`.
- User-side tests and training are pending. The larger context and corpus are experiments; they do not guarantee more natural output or general language understanding.

## NOVA 1.0 — Runtime verification completed (2026-12-26)

- User ran `python -m unittest test_neural_text_10.py`; all 4 tests passed (`Ran 4 tests in 0.002s`, `OK`).
- User trained the model with `python train_text_10.py` using 60 training sentences and a 214-character vocabulary for 25 epochs.
- Training loss decreased from 4.9045 (epoch 1) to 0.8463 (epoch 25).
- The trained model was saved as `data/model_1_0.json`.
- User ran `python main_generate_10.py` and supplied these sample outputs:
  - `こんにちは` → `こんにちは元気に出発しよう。`
  - `ねこ` → `ねこが窓の外を眺めていことを心その調子で進めるといい天気だよ。`
  - `今日は` → `今日はどんなことを勉強したよ。`
- These results confirm that the trained neural model launches and generates text from the tested prompts. Some output is awkward or incoherent; this small sample does not establish general Japanese understanding or conversational ability.

## NOVA 1.0 — Verification completed (2026-12-26)\n\n- All 4 tests in `test_neural_text_10.py` passed (`Ran 4 tests in 0.002s`, `OK`).\n- Training completed on 60 sentences with a 214-character vocabulary for 25 epochs. Loss decreased from 4.9045 to 0.8463.\n- Saved model: `data/model_1_0.json`.\n- Interactive generation produced sample continuations for `こんにちは`, `ねこ`, and `今日は`; some output was natural while other parts were awkward or incoherent.\n- This verifies a small neural character-generation experiment only; it does not establish general language understanding.\n\n

## NOVA 1.0 — First character-level neural text generator (unit tests, training, and sample generation verified)

NOVA 1.0 introduces a small neural network that predicts the next character from the previous two characters. It is separate from the Markov generator in 0.9.x.

- `neural_text_model.py`: one-hidden-layer network with tanh hidden activations and softmax next-character probabilities; training uses backpropagation and cross-entropy loss.
- `train_text_10.py`: trains on the small Japanese example corpus already used by NOVA 0.9.x and saves `data/model_1_0.json`.
- `main_generate_10.py`: interactive generation from a starting phrase.
- `test_neural_text_10.py`: checks probability normalization, a training update, save/load consistency, and seed-preserving generation.

Run in Codespaces:

```bash
git pull --rebase origin main
python -m unittest test_neural_text_10.py
python train_text_10.py
python main_generate_10.py
```

A follow-up correction aligned character IDs between the input embeddings and output targets (model commit `0edaea6`, test update `63ddd4e`). The model is intentionally tiny and trained on a small corpus. It may produce repetitive or incoherent text and does not have general language understanding. User verification: `python -m unittest test_neural_text_10.py` passed all 4 tests (`Ran 4 tests in 0.002s`, `OK`). Training on 60 sentences and a 214-character vocabulary completed for 25 epochs; loss decreased from 4.9045 to 0.8463 and the model was saved to `data/model_1_0.json`. Interactive samples: `こんにちは` → `こんにちは元気に出発しよう。`; `ねこ` → `ねこが窓の外を眺めていことを心その調子で進めるといい天気だよ。`; `今日は` → `今日はどんなことを勉強したよ。` These are a few sample outputs, not proof of general language understanding.


### NOVA 0.9.2 — Unit tests and interactive samples verified

- User ran `python -m unittest test_text_generator.py`; all 6 tests passed (`Ran 6 tests ... OK`).
- User also checked four interactive prompts: `ねこ`, `学校`, `プログラミング`, and `今日は`. All four produced readable continuations in the supplied sample run.
- The programming prompt now continues rather than returning only the input.
- These are six automated tests and four qualitative samples; they do not establish general language understanding. NOVA remains a small character-level variable-order Markov generator.
# NOVA

**NOVA** is the project's AI brand name: *Neural Oriented Virtual Assistant*.

## NOVA 1.2 — User verification completed (2026-12-26)

- User reported all 4 tests in `test_neural_text_12.py` passing.
- Training completed on 100 sentences with a 290-character vocabulary, context size 4, and hidden size 32.
- Loss decreased from 4.9945 (epoch 1) to 0.5249 (epoch 25); model saved to `data/model_1_2.json`.
- User tested `こんに`, `ねこ`, `今日は`, and `プログラミング`. Several continuations were readable, while the cat sample contained character errors.
- Repeat penalty discourages immediate identical-character repeats only; it does not add grammar or semantic understanding.

## NOVA 1.3 — Longer-repeat-aware generation (implementation committed; user tests pending)

- Added a 150-sentence corpus in `neural_text_corpus_13.py`.
- Added optional n-gram repetition penalty to the shared character generator. NOVA 1.3 combines it with the existing immediate-character penalty.
- Added `train_text_13.py` (context size 4, hidden size 40, 25 epochs), `main_generate_13.py`, and `test_neural_text_13.py`.
- The new model saves separately to `data/model_1_3.json`; earlier model files are preserved.
- Run: `git pull --rebase origin main`, `python -m unittest test_neural_text_13.py`, `python train_text_13.py`, then `python main_generate_13.py`.
- Source commits: model `934b8ea`, corpus `4bcf89c`, training `c4c8d2a`, runner `b39bfb0`, tests `bad5791`.
- User-side tests and training are pending. Repetition penalties change sampling probabilities; they do not guarantee better grammar or meaning.


**NOVA** is an experimental, from-scratch AI project.

It uses a small neural network implemented with **plain Python**:
- no external AI APIs
- no pretrained models
- no machine-learning frameworks
- forward propagation, backpropagation, and gradient descent implemented in this repository

## NOVA 0.3 — Character-pattern classifier

NOVA 0.3 classifies short Japanese phrases into あいさつ, 感謝, and 別れ using a fixed character-presence vector. This is a limited pattern-classification experiment, not general language understanding.

Run:

```bash
python train.py
python main.py
```

The trained parameters are stored in `data/model.json`. The NOVA 0.2 model is preserved as `data/model_0_2.json`.

## NOVA 0.4 — Word-category classifier

NOVA 0.4 adds a small fixed Japanese vocabulary and longest-match tokenizer. It recognizes known words and classifies them as 食べ物, 動物, or 乗り物.

The first 0.4 model successfully classified tested single words. A mixed input such as `りんごねこ` exposed a limitation: the old runner selected only one category even when multiple category scores were high.

## NOVA 0.4.1 — Multi-label word categories (verified)

Version 0.4.1 trains on all single known words and two-word combinations with multi-hot targets. The runner displays all categories whose scores are at least 0.5. The model is saved separately as `data/model_0_4_1.json`.

The user verified `りんご` → 食べ物, `ねこ` → 動物, `でんしゃ` → 乗り物, and `りんごねこ` → 食べ物+動物.

## NOVA 0.5 — Short-text word-count experiment (verified)

Version 0.5 extends the fixed-vocabulary experiment to short text containing up to three known words:
- `sentence_features.py` converts text into a capped word-count vector (counts 0–3).
- `train_sentences.py` trains on all 1-, 2-, and 3-word combinations with multi-label targets.
- `main_sentences.py` classifies short text and displays all active categories.
- The new model is saved as `data/model_0_5.json`, preserving earlier models.

Run in Codespaces:

```bash
python train_sentences.py
python main_sentences.py
```

Try `りんごとねこ`, `ねことでんしゃ`, and `りんご、ねこ、でんしゃ`. The tokenizer ignores particles, punctuation, and word order; this is a bag-of-words-style experiment, not full sentence or grammar understanding. The user verified single-, two-, and three-category inputs, including `りんごねこでんしゃ` → 食べ物+動物+乗り物 (scores 0.9977, 0.9986, 0.9968).

## NOVA 0.6 — Japanese phrase-pattern experiment (implementation added; testing pending)\n\nVersion 0.6 adds selected verb and particle features alongside the existing fixed noun vocabulary:\n- `phrase_features.py` encodes known nouns, selected verbs (`いる`, `食べる`, `乗る`, `好き`, `鳴く`, `走る`), and particles (`が`, `を`, `に`).\n- `train_phrases.py` trains a separate model using noun-only examples and simple phrase patterns for the three categories.\n- `main_phrases.py` runs phrase classification.\n- The model is saved as `data/model_0_6.json`; earlier models are preserved.\n\nRun in Codespaces:\n\n```bash\npython train_phrases.py\npython main_phrases.py\n```\n\nTry `ねこがいる`, `りんごを食べる`, `でんしゃに乗る`, `いぬが鳴く`, `くるまが走る`, and `パンが好き`. This is still a small fixed-vocabulary pattern experiment, not general Japanese grammar or meaning understanding. Training and user testing are pending.\n\n

## NOVA 0.6 — Japanese phrase-pattern experiment (six tests passed)

The 0.6 model uses a small fixed noun vocabulary plus selected verbs and particles. The user tested six prepared phrases and all six were classified correctly. This is a controlled phrase-pattern experiment, not general Japanese understanding.

Run in Codespaces:

```bash
python train_phrases.py
python main_phrases.py
```

## NOVA 0.7 — Response selection prototype (3/3 user tests passed)

- `main_chat.py` loads the existing NOVA 0.3 character-pattern model.
- It predicts one of three intent-like categories: あいさつ, 感謝, or 別れ.
- It selects a prepared Japanese reply for the predicted category and asks for another wording when confidence is low.
- This version selects from prepared replies; it does not generate arbitrary text or answer unrestricted questions.

Run in Codespaces:

```bash
python main_chat.py
```

Try `こんにちは`, `ありがとう`, and `さようなら`. The user confirmed all three categories and selected replies worked in the CLI (3/3 prepared tests).

## NOVA 0.8 — Context-aware conversation prototype (conversation flow user-tested)

- Added `main_chat_08.py`, which keeps the latest 10 user/NOVA exchanges in memory during one run.
- After a greeting, it can respond to a follow-up such as `元気？`, then understand a simple answer such as `元気だよ` using the current conversation state.
- Added `/history` to display the current session and `/reset` to clear it.
- Added `test_chat_08.py` with basic tests for follow-up context, history limits, and reset behavior.
- The program uses the existing NOVA 0.3 classifier for the known greeting / gratitude / farewell categories. Context-specific follow-ups use small explicit rules.
- Session history is temporary and is lost when the program exits. This version does not yet save conversations to files or accounts.

Run in Codespaces:

```bash
git pull --rebase origin main
python main_chat_08.py
```

Try `こんにちは` → `元気？` → `元気だよ`, then enter `/history`. Run the basic tests with `python -m unittest test_chat_08.py`.

## Requirements

- Python 3.10 or newer
- No third-party packages

## Project structure

```
NOVA/
├── data/
│   ├── model.json
│   ├── model_0_2.json
│   ├── model_0_4.json
│   └── model_0_4_1.json       # generated by train_words.py
├── index.html
├── main.py
├── main_words.py
├── neural_network.py
├── text_features.py
├── train.py
├── train_words.py
└── word_features.py
```

## Roadmap

- 0.1: Learn XOR.
- 0.2: Learn AND / OR / XOR.
- 0.3: Classify a few Japanese character patterns.
- 0.4: Add word-level features and word-category classification.
- 0.4.1: Support multiple categories in short combinations of known words (verified).
- 0.5: Classify short text using capped word-count features and up to three known words (verified).
- 0.6: Experiment with simple Japanese phrase patterns using known nouns, selected verbs, and particles (six prepared tests passed).
- 0.7: Select a prepared reply using the 0.3 text-pattern classifier (three prepared user tests passed).
- 0.8: Use short in-session context for a simple follow-up conversation (implementation added; testing pending).
- 1.0: First small conversational-AI milestone, built through incremental experiments.
- After 1.0: Add accounts, sign-in, and per-user conversation history.

NOVA is a learning project. Early versions are intentionally small and limited; each milestone must be tested before being marked complete.


## NOVA 0.9 — Character Markov text-generation experiment (4 unit tests passed)

- Added `text_generator.py`, a character-level Markov generator trained from a tiny built-in Japanese example corpus.
- Added `main_generate_09.py` for interactive generation from an optional starting phrase.
- Added `test_text_generator.py` for basic generation and length tests. The user ran `python -m unittest test_text_generator.py`; all 4 tests passed.
- This is a statistical next-character experiment, not a neural language model. It can produce awkward or meaningless combinations and does not understand prompts.

Run in Codespaces:

```bash
git pull --rebase origin main
python main_generate_09.py
```

Run tests:

```bash
python -m unittest test_text_generator.py
```


## NOVA 0.9.1 — Expanded Japanese Markov corpus (runtime testing pending)

- Expanded the built-in Japanese sample corpus in `text_generator.py` from 15 to 50 short sentences.
- Added examples covering greetings, daily life, school, programming, animals, food, seasons, and learning.
- The character-level Markov algorithm is unchanged. More examples may broaden local character transitions, but do not give NOVA semantic understanding.
- Implementation commit: `0ebe3ed`.
- Runtime generation and regression tests for 0.9.1 are pending.


## NOVA 0.9.2 — Variable-order Markov generation (implementation committed; runtime tests pending)

- Updated `text_generator.py` to learn transitions for context lengths from 1 to 3 characters.
- Generation now tries the longest matching context and backs off to shorter known contexts when a longer one has no continuation.
- Expanded the sample corpus with additional programming, school, and everyday Japanese sentences, including examples beginning with `プログラミング`.
- Updated `main_generate_09.py` to display the 0.9.2 version.
- Expanded `test_text_generator.py` with checks for shorter-context fallback and a programming-related starting phrase.
- This remains a small character-level Markov experiment. Context backoff can reduce abrupt stopping, but it does not understand meaning or guarantee natural sentences.
- Source commits: `31bf683` (generator), `71fd28a` (runner), `be29def` (tests), followed by a test-fixture correction.

Run in Codespaces:

```bash
git pull --rebase origin main
python -m unittest test_text_generator.py
python main_generate_09.py
```

User ran `python -m unittest test_text_generator.py`; all 6 tests passed (`Ran 6 tests ... OK`).


### NOVA 0.9.2 — Interactive generation samples checked

The user ran the updated interactive generator and supplied four sample results:
- `ねこ` → `ねこが窓の外を眺めていたの？`
- `学校` → `学校で勉強したよ。また明日話そうね！`
- `プログラミング` → `プログラミングは試しながら覚えるといいね。`
- `今日は` → `今日は少し疲れたかな？`

These four examples show useful continuations for the tested prompts, including the previously unproductive `プログラミング` seed. This is a small user-provided sample, not a broad language-quality evaluation. The user subsequently ran `python -m unittest test_text_generator.py`; all 6 tests passed (`Ran 6 tests ... OK`).


## NOVA 1.4 — Top-k sampling (implementation committed; user tests pending)

- Added optional top-k sampling to the shared character generator. It keeps only the k highest-probability next-character choices and renormalizes them before sampling.
- Added `main_generate_14.py`, which reuses the user-trained `data/model_1_3.json` weights and applies top-k=8 alongside the existing repetition penalties.
- Added `test_neural_text_14.py` for top-k selection, normalization, validation, and generation.
- No new training run is required for 1.4; it changes decoding/sampling, not the learned weights. Run `python -m unittest test_neural_text_14.py`, then `python main_generate_14.py`.
- User verification is pending. Top-k narrows the sampling choices; it does not add grammar or semantic understanding.
