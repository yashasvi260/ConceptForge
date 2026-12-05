import type { DeepLesson } from "../../../core/types";
import { part } from "./files";

export const llmNames: DeepLesson = {
  why: [
    "Lesson 7 described each topic with words like \"card, new, arrive, long, received\". An analyst can decode that, but a report, a dashboard or a routing rule wants a name: \"Card Delivery Status\". BERTopic can ask a generative model for one. It makes one call per topic and puts the topic's keywords and a few of its documents into the prompt. The clustering and the keywords don't change; the LLM only writes the label.",
    "What goes into the prompt decides the name. We recorded gemma4:12b at temperature 0 naming all 18 topics from three prompts: keywords only, documents only, and both. From keywords alone it calls the change_pin topic \"PIN and Vacation Inquiries\", because three queries about a holiday in Spain put \"spain\" and \"vacation\" among its keywords. From three documents alone it calls mobile_wallet \"American Express Apple Pay Top Up\", although only 4 of the topic's 34 queries mention American Express. A small model, Flan-T5-base, answers \"customer messages\" or something as generic for 9 of 18 topics.",
    "Names are also hard to score. Judged by how close each description is to its intent's name, plain c-TF-IDF keywords point to the right intent more often (16 of 18) than any of gemma's names (15). In this lesson you'll build the prompt and the representative documents BERTopic sends, and the judge that compares names with intents.",
  ],
  worked: [
    { kind: "text", text: "First, every topic's names. The three gemma4:12b columns differ only in what the prompt contained; the last column is a much smaller model given keywords and documents:" },
    {
      kind: "table",
      caption: "Names for every topic: gemma4:12b from three prompts, and Flan-T5-base",
      columns: ["topic (majority intent)", "gemma4:12b, keywords only", "gemma4:12b, documents only", "gemma4:12b, both", "Flan-T5-base, both"],
      rows: [
        ["card_arrival (67%)", "Delayed Card Delivery", "Card Delivery Status", "New Card Delivery Status", "customer messages"],
        ["mobile_wallet (88%)", "Payment and Device Issues", "American Express Apple Pay Top Up", "American Express Apple Pay Issues", "Apple Pay"],
        ["atm_declined (91%)", "ATM Withdrawal Issues", "ATM Cash Withdrawal Issues", "ATM Cash Withdrawal Issues", "customer messages"],
        ["pin_blocked (97%)", "PIN and Account Lock Issues", "Account Blocked by PIN", "Account Locked by PIN", "customer messages"],
        ["exchange_rate (97%)", "Foreign Exchange Rates", "Exchange Rate Inquiries", "Exchange Rate Inquiries", "how do you find the exchange rate?"],
        ["close_account (100%)", "Account Closure Requests", "Account Deletion Requests", "Account Deletion Requests", "customer service"],
        ["age_limit (100%)", "Family Account Services", "Opening Children's Accounts", "Opening Children's Accounts", "Can my children open an account?"],
        ["wrong_rate (100%)", "Incorrect Purchase Rates", "Incorrect Exchange Rate", "Incorrect Exchange Rate Issues", "An incorrect exchange rate was applied to an item I bought."],
        ["charged_twice (100%)", "Duplicate Transaction Charges", "Duplicate Charges", "Duplicate Charges", "customer messages"],
        ["change_pin (100%)", "PIN and Vacation Inquiries", "Change Card PIN", "Change Card PIN", "How do I change my card PIN?"],
        ["refund_missing (100%)", "Missing Refund or Statement", "Missing Refund Inquiry", "Missing Refund on Statement", "customer complaints"],
        ["verify_identity (100%)", "Identity Verification Requirements", "Identity Verification Process", "Identity Verification Process", "What ID do I need to verify my identity?"],
        ["forgot_passcode (100%)", "Password Reset Assistance", "Passcode Reset Assistance", "Passcode Reset Assistance", "customer messages"],
        ["top_up_limits (100%)", "Daily Spending Limits", "Top-up Limits", "Top-up Limits", "Do you limit my top-ups?"],
        ["lost_phone (96%)", "Lost or Stolen Phone Access", "Lost or Stolen Phone", "Lost or Stolen Phone", "customer messages"],
        ["top_up_failed (100%)", "Card Transaction Failures", "Top-up Failure Issues", "Card Top-up Failures", "Customer messages"],
        ["atm_fee (100%)", "Cash Withdrawal Fees", "Cash Withdrawal Fee Inquiry", "Cash Withdrawal Fees", "Why was there a fee on my cash withdrawal?"],
        ["delivery_time (100%)", "Delivery Date and Timing", "US Delivery Time", "US Delivery Time Estimates", "What is the delivery time to the US?"],
      ],
      source: "worked/llm-names.py",
    },
    { kind: "text", text: "Next, a check that needs no human: embed each description and the 18 intent names (\"card arrival\", …) and ask whether a description is closest to its own intent. Two embedding models act as judges:" },
    {
      kind: "table",
      caption: "Which description is closest to its own intent's name (of 18 intents)",
      columns: ["description", "closest to own intent (MiniLM)", "mean rank (MiniLM)", "closest to own intent (bge-small)", "mean rank (bge-small)"],
      rows: [
        ["c-TF-IDF top 5 words", "16 of 18", 1.11, "17 of 18", 1.06],
        ["KeyBERTInspired top 5 words", "8 of 18", 3.72, "9 of 18", 3.33],
        ["gemma4:12b, keywords only", "15 of 18", 1.56, "15 of 18", 1.28],
        ["gemma4:12b, documents only", "15 of 18", 1.22, "15 of 18", 1.33],
        ["gemma4:12b, keywords and documents", "15 of 18", 1.28, "15 of 18", 1.5],
        ["Flan-T5-base, keywords and documents", "9 of 18", 3.83, "9 of 18", 3.83],
      ],
      source: "worked/llm-names.py",
    },
    { kind: "text", text: "Finally, the documents behind one name. These are topic 6's documents most similar to the topic by c-TF-IDF, and whether BERTopic kept them as representative:" },
    {
      kind: "table",
      caption: "Topic 6 (age_limit): its most representative documents by c-TF-IDF similarity",
      columns: ["document", "similarity to topic", "BERTopic kept it"],
      rows: [
        ["Can my children open an account?", 0.571, "yes"],
        ["How do I open an account for my children?", 0.571, "yes"],
        ["Can I open an account for my children?", 0.571, "no"],
        ["How can I open an account for my children?", 0.571, "yes"],
        ["How old do kids have to be to open an account?", 0.5575, "no"],
        ["Do you have an age limit?", 0.5012, "no"],
      ],
      source: "worked/llm-names.py",
    },
  ],
  concept: [
    {
      heading: "One call per topic: what BERTopic sends",
      paragraphs: [
        "BERTopic's LLM representations (OpenAI, LlamaCPP, TextGeneration, LangChain and others) share one pattern; here it is as the OpenAI one implements it. After c-TF-IDF has found each topic's keywords, they fill a prompt template in which `[KEYWORDS]` becomes the keywords joined by commas and `[DOCUMENTS]` becomes the representative documents, one \"- \" line each. Then they call the model once per topic, the noise topic −1 included, and use the answer as the topic's label. `nr_docs` sets how many documents go in (4 by default), and `doc_length` with `tokenizer` cuts long ones short. To use a local model, BERTopic's documentation passes an `openai.OpenAI` client whose base_url points at Ollama.",
        "Our recordings use the same construction with our own templates and the 3 representative documents BERTopic stores per topic. The lab shows each of the 54 prompts exactly as it was sent, and the exercise rebuilds them character for character. At temperature 0 the same prompt gives the same name, so recording the prompt is enough to check a name later. Change one keyword and you have a different prompt, and possibly a different name.",
      ],
      mistake: "Letting the LLM label replace the keywords. With a single representation model the label becomes the topic's only description, and you lose the words that let you check it. Pass a dict instead (`{\"Main\": ..., \"Name\": llm}`) so BERTopic keeps both; the extra ones are in `topic_aspects_`.",
      lab: { view: "names-prompt", label: "One prompt, one name", task: "Pick topic 9 (change_pin) and switch between the three prompts. Which words in the keywords-only prompt explain its name?" },
    },
    {
      heading: "Representative documents",
      paragraphs: [
        "BERTopic picks a topic's representative documents with c-TF-IDF, not embeddings. It samples up to 500 of the topic's documents, turns each into word counts weighted by the same idf as the topic, and keeps the documents with the highest cosine similarity to the topic's c-TF-IDF row. With 30-odd queries per topic every document is a candidate.",
        "The documents that win share the topic's most frequent words, so they tend to be near-duplicates of each other. In topic 6 (age_limit), four queries about opening an account for children tie at 0.571, and BERTopic keeps three of them. Which three is arbitrary: it uses `np.argpartition`, which doesn't promise an order among ties. \"Do you have an age limit?\" comes sixth. Shown those three documents, gemma names the topic \"Opening Children's Accounts\". That describes those documents well, and the intent's own name, age limit, less well.",
        "The LLM representations can pass `diversity` to pick documents by maximal marginal relevance instead (lesson 7's method, applied to documents), so the prompt shows different kinds of query.",
      ],
      formula: {
        expr: "sim(d, c) = cos(n_d ⊙ idf, n_c ⊙ idf)    idf = log(1 + A / f)",
        symbols: [
          { sym: "n_d, n_c", meaning: "word counts of document d and of topic c (all its documents together)" },
          { sym: "⊙", meaning: "elementwise product; the idf is lesson 7's" },
        ],
        example: "Topics {\"card late\", \"card card\"} and {\"rate wrong\", \"wrong rate\"}: \"rate wrong\" has exactly its topic's words, similarity 1; \"card late\" covers topic 0 better than \"card card\".",
      },
      mistake: "Treating the representative documents as a fair sample of the topic. They're its most typical documents by word overlap, often near-copies of one another. A name written from them describes them, so read a random sample of the topic as well.",
      lab: { view: "names-docs", label: "Representative documents", task: "Pick topic 6, then topic 1 (mobile_wallet). How many of the top documents say much the same thing, and what does the topic contain beyond them?" },
    },
    {
      heading: "What the prompt decides, and what the model size decides",
      paragraphs: [
        "Each kind of input fails in its own way. Keywords alone mislead when a few documents inject their words: \"spain\" and \"vacation\" come from three of change_pin's queries, and gemma reads them as a theme. They also carry lesson 7's stop-word damage: top_up_failed has lost \"top\" and \"up\", and keywords alone give \"Card Transaction Failures\". Documents alone mislead when the three representative documents are narrow: two of mobile_wallet's three mention American Express, which 4 of its 34 queries do. Giving both fixes change_pin and top_up_failed (\"Change Card PIN\", \"Card Top-up Failures\") and keeps American Express.",
        "Model size matters more than any prompt. Flan-T5-base, an instruction-tuned T5 with 248M parameters (Chung et al. 2022), got keywords and documents too. It answered \"customer messages\", \"customer service\" or \"customer complaints\" for 9 topics and copied a representative query word for word for 7. gemma4:12b gave 18 different names with every prompt; only one, \"American Express Apple Pay Top Up\", broke the 2-to-5-word limit. If your model is small, check for repeated names before trusting them.",
      ],
      mistake: "Comparing prompts by eye on one or two topics. Changes that fix one topic break another; record the names for every topic and every prompt at temperature 0, and compare them side by side.",
      lab: { view: "names-prompt", label: "One prompt, one name", task: "Find a topic where the documents-only name is better than the keywords-only name, and one where it's worse. Then connect your own Ollama and try a prompt of your own." },
    },
    {
      heading: "Judging names automatically",
      paragraphs: [
        "With the true intents hidden from the pipeline but known to us, we can ask whether a name points to its intent. Embed the name and the 18 intent names, and see where the topic's own intent ranks by cosine similarity: rank 1 means it's the closest. Two judges, all-MiniLM-L6-v2 and bge-small-en-v1.5, give gemma's names 15 of 18 for every prompt and the c-TF-IDF top five words 16 and 17.",
        "That doesn't mean keywords are better names. The intent ids are built from words that occur in the queries (\"card arrival\", \"top up limits\"), so a list of the queries' own words matches them easily. Some of gemma's misses are good descriptions: \"Opening Children's Accounts\" for age_limit, or \"Incorrect Exchange Rate\" for wrong_rate, which the judges put closest to exchange_rate. The judge catches what is clearly wrong (Flan-T5's \"customer messages\", 9 of 18; KeyBERTInspired's generic words, 8 or 9) but can't rank good names. Without labels, read the name beside the keywords and a random sample of documents.",
      ],
      formula: {
        expr: "rank(t) = 1 + |{u : sim(name_t, intent_u) > sim(name_t, intent_t)}|",
        symbols: [{ sym: "sim", meaning: "cosine similarity of the two texts' embeddings" }],
        example: "Similarities 0.5, 0.4 and 0.3 to intents 0, 1 and 2 for topic 1, whose own intent is 1: one intent is closer, so rank 2.",
      },
      lab: { view: "names-judge", label: "Does the description point to its intent?", task: "Compare gemma's names from both prompts with the c-TF-IDF words. Read the misses: which are wrong, and which are good names the judge doesn't recognise?" },
    },
  ],
  guided: "Before opening **One prompt, one name**, predict what gemma4:12b calls the change_pin topic when it sees only the keywords. Then, before **Does the description point to its intent?**, predict whether gemma's names or the c-TF-IDF words match the intent names more often.",
  build: {
    id: "m07-llm-names",
    title: "Build the naming prompt and judge the names",
    packages: ["numpy"],
    data: "m07",
    parts: [
      part("llm-names", "p1", "Build the exact prompt sent to gemma4:12b from the templates, the keywords and the documents.", ["Copy `templates` into `parts`, then replace `{keywords}` and `{docs}` in those two parts.", "`\"\\n\\n\".join(parts[k] for k in templates[\"variants\"][variant])`."]),
      part("llm-names", "p2", "Score every document against its topic as BERTopic does and pick the representative documents.", ["Topic rows: `C = np.array([X[topics == c].sum(axis=0) for c in classes])`; idf as in lesson 7.", "Pick each document's topic row with `W[[classes.index(t) for t in topics]]` and take the row-wise cosine."]),
      part("llm-names", "p3", "Judge descriptions: where does each topic's own intent rank?", ["`np.diag(S)` holds each topic's similarity to its own intent.", "Count, per row, the entries larger than the diagonal one: `(S > own[:, None]).sum(axis=1) + 1`."]),
    ],
  },
  local: [],
  checks: [
    { id: "m07-ln-keywords", prompt: "From keywords alone, gemma4:12b names the change_pin topic \"PIN and Vacation Inquiries\". What went wrong?", options: ["The model is too small", "Three of the topic's queries mention a holiday in Spain, which put \"spain\" and \"vacation\" among its c-TF-IDF keywords; the model took them as a theme", "Temperature 0 makes names random", "The topic contains vacation queries from another intent"], correctIndex: 1, explanation: "Keywords favour words concentrated in one topic, even if few documents use them. With the documents in the prompt too, gemma answers \"Change Card PIN\"." },
    { id: "m07-ln-docs", prompt: "Why do BERTopic's representative documents for a topic often say nearly the same thing?", options: ["BERTopic picks them at random", "They're the documents with the highest c-TF-IDF similarity to the topic, so they share its most frequent words, and near-duplicates tie", "They're the shortest documents", "UMAP puts them in the middle"], correctIndex: 1, explanation: "In topic 6 four queries about opening an account for children tie at 0.571. Pass `diversity` to the LLM representation to get varied documents." },
    { id: "m07-ln-judge", prompt: "The c-TF-IDF top five words land closest to their own intent's name more often (16 of 18) than gemma's names (15). What should you conclude?", options: ["Keywords make better names", "The judge favours lists of the queries' own words because the intent ids reuse them; it catches bad names but can't rank good ones", "gemma4:12b is a weak model", "Embedding judges are always right"], correctIndex: 1, explanation: "Some misses are good names, such as \"Opening Children's Accounts\" for age_limit. Flan-T5's generic names (9 of 18) are the kind of failure the judge does catch." },
  ],
  oneSentence: "BERTopic names each topic with one LLM call built from its keywords and its most c-TF-IDF-typical documents; the prompt's contents and the model's size decide the name, so keep the keywords beside it and check names against the documents, not just a similarity score.",
  deeper: [
    { label: "BERTopic documentation, 6B. LLM & Generative AI", url: "https://maartengr.github.io/BERTopic/getting_started/representation/llm.html", adds: "The [KEYWORDS] and [DOCUMENTS] tags, nr_docs, diversity and truncation, and using a local model through Ollama." },
    { label: "BERTopic documentation, 6C. Multiple Representations", url: "https://maartengr.github.io/BERTopic/getting_started/multiaspect/multiaspect.html", adds: "Keeping keywords and LLM names side by side with a dict of representation models and topic_aspects_." },
    { label: "Chung et al. (2022), Scaling Instruction-Finetuned Language Models", url: "https://arxiv.org/abs/2210.11416", adds: "The Flan-T5 models: how instruction tuning works, and how much model size matters." },
  ],
};
