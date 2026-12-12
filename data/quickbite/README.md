# QuickBite: my own domain dataset (in progress)

QuickBite is a fictional food delivery app. This folder will hold customer messages that I write myself and label myself, for three tasks of rising difficulty:

| Folder | Task | Answer | Scored by |
|---|---|---|---|
| `intent/` | Which problem is this? | one of 13 labels | exact label match |
| `extract/` | Pull out order id, item, amount, issue, refund wish, negation | JSON object | exact match on every field (field F1 also reported) |
| `refund/` | How much refund does the written policy give? | `{"refund_inr": N}` | exact match |

Right now only the manifests, the label guide and a draft refund policy exist. **There are no examples yet**, so these folders do not load as datasets until `examples.jsonl` files are added.

## How the data gets made

1. Edit `REFUND_POLICY.md` and `LABEL_GUIDE.md` until I am happy with them. Changing the policy later changes the dataset hash, so policies decided on the old text become provisional again.
2. Write messages. Most should be in my own words, covering every intent and the hard slices in the guide. Record `written_by` on each one.
3. **Pass 1:** label every message into `labels/pass1.csv` (columns `id,text,label,slices,labeled_on`). Copy `labels/TEMPLATE.csv` to start.
4. Wait at least three days without looking at pass 1.
5. **Pass 2:** label the same ids, in a shuffled order, into `labels/pass2.csv`.
6. Measure agreement and get a review sheet:

   ```bash
   uv run switchyard kappa data/quickbite/labels/pass1.csv data/quickbite/labels/pass2.csv --disagreements data/quickbite/labels/review.csv
   ```

7. Resolve every row in `review.csv` (the `final` column), update the guide if a rule was missing, and write the final `examples.jsonl` files.
8. Run `uv run switchyard leakage --dataset data/quickbite/intent` before any model sees the data.

The label files are kept in the repository, so the agreement numbers can be checked by anyone.
