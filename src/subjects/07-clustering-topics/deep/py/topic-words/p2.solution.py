import numpy as np

def mmr(topic_sim, word_sim, words, diversity=0.3, top_n=10):
    """Maximal marginal relevance: start with the word most similar to the topic, then repeatedly add the word with
    the best (1 − diversity) × similarity to the topic − diversity × its highest similarity to a word already picked."""
    topic_sim, word_sim = np.asarray(topic_sim), np.asarray(word_sim)
    picked = [int(topic_sim.argmax())]
    rest = [i for i in range(len(words)) if i != picked[0]]
    for _ in range(top_n - 1):
        score = (1 - diversity) * topic_sim[rest] - diversity * word_sim[np.ix_(rest, picked)].max(axis=1)
        picked.append(rest.pop(int(score.argmax())))
    return [words[i] for i in picked]

words = ["card", "cards", "arrive", "mail"]
topic_sim = [0.9, 0.85, 0.6, 0.5]
word_sim = [[1, 0.95, 0.3, 0.2], [0.95, 1, 0.3, 0.2], [0.3, 0.3, 1, 0.4], [0.2, 0.2, 0.4, 1]]
print(mmr(topic_sim, word_sim, words, 0.0, 2), mmr(topic_sim, word_sim, words, 0.5, 2))
