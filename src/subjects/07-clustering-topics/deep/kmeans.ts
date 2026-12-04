import type { DeepLesson } from "../../../core/types";
import { localListing, part } from "./files";

export const kmeans: DeepLesson = {
  why: [
    "k-means is the clustering method most people try first, and often the one they keep. It's simple enough to write in twenty lines, it runs in seconds on millions of points, and its output is easy to use: k centres, and every point belongs to the nearest one. A new query can be put in a cluster by finding its nearest centre, with no refitting.",
    "It also makes three demands that matter for topic discovery. You must choose k before you know how many topics there are. Every query must go into some cluster, even one that fits nowhere. And the answer depends on where the algorithm starts, so two runs with different seeds can disagree. Lesson 1 showed that k-means with k = 18 reaches ARI 0.877 on our queries. This lesson shows what's behind that number: how much of it came from the starting centres and from knowing k.",
    "Understanding these limits explains why BERTopic uses a density method by default (lesson 6), and when you should swap k-means back in.",
  ],
  worked: [
    { kind: "text", text: "Same data, same k = 18, same algorithm; only the starting centres change. Each row is 100 runs of the numpy k-means you'll write, except the last, which is scikit-learn's:" },
    {
      kind: "table",
      caption: "Where k-means starts decides where it ends: 100 runs of k = 18 from each kind of start",
      columns: ["start", "inertia at start", "inertia at end", "iterations", "ARI (mean)", "ARI range"],
      rows: [
        ["18 random queries", 442.7, 214.4, 8.2, 0.715, "0.553–0.863"],
        ["k-means++", 423.7, 211.9, 7.3, 0.723, "0.583–0.850"],
        ["greedy k-means++ (4 candidates)", 364.3, 204.1, 5.8, 0.79, "0.694–0.878"],
        ["scikit-learn KMeans (greedy k-means++)", "—", 204.2, 6.9, 0.786, "0.607–0.879"],
      ],
      source: "worked/kmeans.py",
    },
    { kind: "text", text: "Even the best start leaves a range of 0.18 in ARI between runs, which is why libraries run several starts and keep the one with the lowest inertia. Now, choosing k when you don't know it:" },
    {
      kind: "table",
      caption: "Choosing k: inertia always falls, silhouette and ARI peak (scikit-learn, best of 10 runs per k)",
      columns: ["k", "inertia", "drop from k − 2", "silhouette", "ARI"],
      rows: [
        [10, 254.3, 22.5, 0.333, 0.609],
        [12, 240.1, 14.1, 0.326, 0.627],
        [14, 221.7, 18.4, 0.357, 0.75],
        [16, 207.9, 13.8, 0.373, 0.799],
        [18, 197.6, 10.3, 0.358, 0.877],
        [20, 190.6, 7, 0.364, 0.858],
        [22, 184.6, 6.1, 0.356, 0.823],
        [24, 179, 5.5, 0.353, 0.819],
        [26, 178.9, 0.1, 0.312, 0.809],
        [28, 174.2, 4.7, 0.307, 0.757],
        [30, 169.5, 4.7, 0.315, 0.767],
      ],
      source: "worked/kmeans.py",
    },
    { kind: "text", text: "Finally, k-means puts every query somewhere. These five sit farthest from their centre (the median query is 0.574 away):" },
    {
      kind: "table",
      caption: "Forced to belong: the five queries farthest from their k-means centre (k = 18)",
      columns: ["distance", "intent", "cluster's main intent", "query"],
      rows: [
        [1.132, "card_arrival", "charged_twice", "WHAT IS THE SOLUTION OF THIS PROBLEM"],
        [0.989, "lost_phone", "lost_phone", "Can I use your services without access to the app?"],
        [0.939, "charged_twice", "charged_twice", "Can you explain the various transaction times shown on my statement?"],
        [0.937, "mobile_wallet", "top_up_failed", "Can I use google play as my primary app to Top up?"],
        [0.93, "age_limit", "age_limit", "My daughter needs an acount."],
      ],
      source: "worked/kmeans.py",
    },
  ],
  concept: [
    {
      heading: "Lloyd's algorithm: assign, average, repeat",
      paragraphs: [
        "k-means looks for k centres that make **inertia** small: the sum, over all points, of the squared distance to the nearest centre. The usual way to do it is **Lloyd's algorithm** (Lloyd 1982). Start with k centres. Assign every point to its nearest centre. Move every centre to the mean of the points assigned to it. Repeat until no point changes cluster.",
        "Each half-step can only lower inertia, or leave it unchanged. With the centres fixed, sending each point to its nearest centre is the best possible assignment. With the assignment fixed, the mean is the point with the smallest total squared distance to the members. So inertia falls at every iteration, and since there are only finitely many ways to assign the points, the algorithm stops. On our 540 queries it takes 3 to 18 iterations.",
        "But it stops at a **local** minimum: a partition where no single half-step helps, not necessarily the best one. Finding the best partition is NP-hard in general, so in practice nobody does. That's why the start matters, and why the same k can give ARI 0.55 in one run and 0.86 in another.",
      ],
      formula: {
        expr: "inertia = Σ_i ‖x_i − c_{label(i)}‖²    label(i) = argmin_j ‖x_i − c_j‖²    c_j = mean{ x_i : label(i) = j }",
        symbols: [
          { sym: "x_i", meaning: "the vector of query i (unit length here)" },
          { sym: "c_j", meaning: "centre j; not unit length, since it's an average" },
        ],
        example: "Points (0,0), (0,1), (5,5), (5,6) starting from the first two: one iteration moves the centres to (0, 0.5) and (5, 5.5); inertia 4 × 0.5² = 1.0.",
      },
      lab: { view: "kmeans-steps", label: "Lloyd's iterations", task: "Step through a run from 18 random queries. In which iteration does inertia fall the most, and how many queries still move in the last few iterations?" },
    },
    {
      heading: "Where you start decides where you end",
      paragraphs: [
        "The simplest start picks k random points as centres. It often puts two centres in one dense group and none in another, and Lloyd's iterations rarely fix that: a centre can't cross the space to reach an empty region if nearer points keep it where it is.",
        "**k-means++** (Arthur and Vassilvitskii 2007) spreads the start out. The first centre is a random point. Each next centre is drawn with probability proportional to D², the squared distance from a point to its nearest centre so far. Points far from every chosen centre are likely picks, and points next to one almost never are. On well-separated groups this works very well: in the exercise, three far-apart blobs get one starting centre each in 100 of 100 runs, against about a third for random starts. The paper proves the start alone is within a factor of O(log k) of the best inertia, in expectation.",
        "On our 384-dimensional vectors, plain k-means++ barely helps: ARI 0.723 against 0.715. The distances between queries are all similar (lesson 4 measures this), so D² weights are almost uniform and the draw is close to random. The **greedy** variant fixes it. At each step it draws a few candidates (2 + ln k, so 4 for k = 18) and keeps the one that lowers the total D² most. Its start is already far lower (364 against 424), and ARI rises to 0.790. This greedy version is what scikit-learn means by `init=\"k-means++\"`.",
      ],
      formula: {
        expr: "P(pick x) = D(x)² / Σ_y D(y)²    D(x) = distance from x to its nearest chosen centre",
        symbols: [{ sym: "greedy", meaning: "draw 2 + ln k candidates this way; keep the one giving the smallest Σ D² afterwards" }],
        example: "Points at 0, 1 and 3 with a centre at 0: D² = 0, 1, 9, so the odds are 0, 0.1 and 0.9.",
      },
      mistake: "Trusting one run. Since scikit-learn 1.4, `n_init=\"auto\"` runs k-means++ only once. Set `n_init=10` (keep the lowest inertia of 10 starts) and fix `random_state`, or results will change between runs for reasons unrelated to your data.",
      lab: { view: "kmeans-steps", label: "Lloyd's iterations", task: "Switch the start between random, k-means++ and greedy, and try a few seeds each. Which start gives the lowest inertia at iteration 0, and does a lower start always end in a higher ARI?" },
    },
    {
      heading: "Choosing k when you don't know it",
      paragraphs: [
        "Inertia can't pick k: more centres always lower it, down to 0 when every point is its own centre. The **elbow** heuristic looks for the k where the drop suddenly gets smaller. Our drops shrink gradually, from 22.5 at k = 10 to about 5 above k = 22, with no sharp bend. You could argue for anything from 14 to 22. The drop at k = 26 is only 0.1, because the k = 26 run landed in a worse local minimum, not because of structure in the data.",
        "The silhouette (lesson 1) needs no labels and peaks at k = 16. ARI, which needs the labels, peaks at k = 18. The two pairs we made confusable, card_arrival with delivery_time and atm_fee with atm_declined, are close enough that merging them gives a better-separated geometry. Neither number is wrong; they answer different questions.",
        "In practice, choose k from what the clusters are for, then check it. A contact centre may want 6 broad areas; a chatbot needs every distinct answer. Try a few values of k around the internal scores' suggestion, read samples from each cluster, and keep the k whose clusters you could name and use.",
      ],
      mistake: "Reading an elbow into a smooth curve, or taking the silhouette's best k as \"the number of topics\". Both measure geometry. On our data the silhouette picks 16 for 18 real intents.",
      lab: { view: "kmeans-k", label: "Choosing k", task: "Drag k from 10 to 30 and watch the drop bars. Where would you put the elbow? Compare it with the best silhouette and the best ARI." },
    },
    {
      heading: "What k-means assumes, and when to use it anyway",
      paragraphs: [
        "k-means splits the space into convex cells: each point belongs to the nearest centre, so the boundary between two clusters is a straight cut halfway between their centres. That suits compact, round groups of similar size. It suits long, curved or very unequal groups less well, though embeddings of short queries are often round enough.",
        "It also has no notion of noise. \"WHAT IS THE SOLUTION OF THIS PROBLEM\" fits no intent, but it's placed in a charged_twice cluster, and it pulls that cluster's centre towards itself. You can flag points far from their centre afterwards, but the algorithm won't. Density methods (lesson 6) can leave such points out as noise, which is one reason BERTopic uses HDBSCAN by default, though lesson 6 shows that after UMAP this query lands inside a topic anyway.",
        "k-means is still the right choice when you need every document assigned, or when you already know the number of groups, as in our 18-intent test. Its centres also assign new queries cheaply: assigned to the nearest centre, 92.8% of our 180 held-back queries land in a cluster whose main intent is theirs. BERTopic accepts any scikit-learn-style clusterer in place of HDBSCAN, so `KMeans(18)` gives a topic model with no outliers.",
      ],
      mistake: "Reading a k-means cluster's odd members as part of the topic. Sort members by distance to the centre and read both ends: the nearest show what the cluster is, and the farthest show what was forced in.",
      lab: { view: "kmeans-far", label: "Forced to belong", task: "Find the cluster that holds both card_arrival and delivery_time queries. Read its farthest members: which ones would you call outliers?" },
    },
  ],
  guided: "Before opening **Lloyd's iterations**, predict which start (random, k-means++ or greedy) ends with the highest ARI on average, and whether plain k-means++ beats random starts on these 384-dimensional vectors. Try several seeds of each, then compare with the first worked table.",
  build: {
    id: "m07-kmeans",
    title: "Write k-means and its starts",
    packages: ["numpy"],
    data: "m07",
    parts: [
      part("kmeans", "p1", "Write Lloyd's algorithm: move centres to their points' means, reassign, stop when nothing changes.", ["`labels == c` selects one cluster's points; `.mean(axis=0)` gives its new centre.", "Count iterations from 1; break when `(new == labels).all()`, otherwise set `labels = new`."]),
      part("kmeans", "p2", "Write k-means++: draw each next centre with probability proportional to D².", ["`sq_dist(X, C).min(axis=1)` is each point's squared distance to its NEAREST centre.", "`rng.choice(len(X), p=weights)` draws one index with those odds."]),
      part("kmeans", "p3", "Make it greedy: draw several candidates per step and keep the one that lowers the total D² most.", ["For candidate c, the new distances are `np.minimum(d, sq_dist(X, X[c][None]).ravel())`.", "Keep the candidate with the SMALLEST sum, then set `d` to its new distances."]),
    ],
  },
  local: [localListing("kmeans-k", "Choosing k and the start on all 77 intents", ["sentence-transformers", "scikit-learn"])],
  checks: [
    { id: "m07-km-inertia", prompt: "Why can't inertia go up during Lloyd's iterations?", options: ["Because the learning rate is small", "Nearest-centre assignment is the best for fixed centres, and the mean is the best centre for fixed members, so neither step can raise it", "Because the vectors are normalised", "It can, which is why libraries run it 10 times"], correctIndex: 1, explanation: "Each half-step solves its own part exactly. Inertia only falls, and the algorithm stops when the assignment stops changing, at a local minimum." },
    { id: "m07-km-start", prompt: "On our 384-dimensional vectors, plain k-means++ gives ARI 0.723 vs 0.715 for random starts, but greedy k-means++ gives 0.790. What explains the difference?", options: ["Greedy k-means++ uses more iterations", "Distances are all similar in 384 dimensions, so D² sampling is nearly uniform; testing several candidates per step and keeping the best restores the spread", "Plain k-means++ has a bug", "The greedy version uses the labels"], correctIndex: 1, explanation: "Greedy starts begin at inertia 364 against 424 for plain k-means++. scikit-learn's default k-means++ is the greedy one, with 2 + ln k candidates per centre." },
    { id: "m07-km-k", prompt: "Your inertia curve falls smoothly with no clear elbow and the silhouette peaks at k = 16. What do you do?", options: ["Use k = 16: it's the number of topics", "Use the k where inertia reaches 0", "Try a few k around 16, read samples from each cluster, and pick the k whose clusters you can name and use", "Use the largest k you can afford"], correctIndex: 2, explanation: "Both signals measure geometry. On our data the silhouette's 16 merges confusable intents; with labels the best is 18. The decision depends on what the clusters are for." },
  ],
  oneSentence: "k-means alternates nearest-centre assignment and averaging until nothing moves, which only finds a local minimum: start it with greedy k-means++, keep the best of several runs, choose k for the clusters' use rather than from inertia, and remember it forces every point into a cluster.",
  deeper: [
    { label: "Arthur & Vassilvitskii 2007, k-means++: The Advantages of Careful Seeding", url: "https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf", adds: "The D² seeding, its O(log k) guarantee, and the greedy variant mentioned in its conclusion." },
    { label: "scikit-learn, K-means user guide", url: "https://scikit-learn.org/stable/modules/clustering.html#k-means", adds: "Inertia, its assumptions about cluster shape, mini-batch k-means for large data, and the n_init and init options." },
  ],
};
