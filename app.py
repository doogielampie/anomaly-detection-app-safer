import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitor', layout='wide')

# ---- load the trained model (unchanged; made in the Colab notebook) ----
bundle = joblib.load('model.joblib')
model = bundle['model']
history_scores = bundle['history_scores']
features = bundle['features']

INPUTS = ['amount', 'customer_typical_amount', 'transactions_last_hour',
          'minutes_since_previous', 'account_age_days']
REQUIRED = ['transaction_id'] + INPUTS


def score(amount, typical, last_hour, gap, age):
    """Turn one transaction into the five features and return its anomaly score."""
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]
    return -model.score_samples(row)[0]


# ---- PROTECTION 1: find rows the model can't score ----
def row_problems(r):
    """Return a list of problems with one transaction. An empty list means it's fine."""
    problems = [f'{c} is missing' for c in INPUTS if pd.isna(r[c])]
    if not pd.isna(r['amount']) and r['amount'] <= 0:
        problems.append('amount is zero or negative')
    if not pd.isna(r['customer_typical_amount']) and r['customer_typical_amount'] <= 0:
        problems.append('customer_typical_amount is zero or negative')
    for c in ['transactions_last_hour', 'minutes_since_previous', 'account_age_days']:
        if not pd.isna(r[c]) and r[c] < 0:
            problems.append(f'{c} is negative')
    return problems


# ---- sidebar: the review budget ----
st.title('Transaction Monitor')
st.write('Each new transaction is scored by Isolation Forest. '
         'If the score is above the cutoff, it goes to review.')

pct = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10, 4)
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('The cutoff is set from past transactions: '
                   'a transaction scoring above it is more unusual than the top '
                   f'{pct}% of history.')

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])

# ---- tab 1: type in one transaction (unchanged) ----
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=1.0, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=1.0, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', min_value=0, value=1)
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=120.0)
    age = c2.number_input('Account age (days)', min_value=0, value=700)

    if st.button('Score this transaction'):
        s = score(amount, typical, last_hour, gap, age)
        if s > cutoff:
            st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
        else:
            st.success(f'OK  (score {s:.3f}, cutoff {cutoff:.3f})')
        share = (history_scores < s).mean() * 100
        st.write(f'This is more unusual than {share:.0f}% of past transactions.')

# ---- tab 2: transactions arriving one by one ----
DATA_FILES = {
    'Normal batch': 'new_transactions.csv',
    'Test: holiday-season batch': 'demo_data/holiday_batch.csv',
    'Test: batch with data errors': 'demo_data/batch_with_errors.csv',
}

with tab2:
    st.write('Press the button. The app receives the new transactions one at a time '
             'and scores each one as it arrives.')
    choice = st.selectbox('Transactions to stream', list(DATA_FILES))
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    if st.button('Start the stream'):
        stream = pd.read_csv(DATA_FILES[choice])

        # PROTECTION 1a: stop before scoring if a required column is missing
        missing = [c for c in REQUIRED if c not in stream.columns]
        if missing:
            st.error(f"The file is missing these columns: {', '.join(missing)}. "
                     'No transactions were scored.\n\n'
                     f"**What to do:** fix the file so it has these columns: {', '.join(REQUIRED)}. "
                     'Then run it again.')
            st.stop()

        box = st.empty()
        counts = st.empty()
        drift_box = st.empty()
        st.subheader('Sent to review')
        table = st.empty()
        st.subheader('Not scored: check by hand')
        st.caption('The model could not score these because of missing or invalid values. '
                   'They are not "ok". Someone needs to look at each one.')
        manual_table = st.empty()
        flagged, manual = [], []
        drift = False

        for i, r in stream.iterrows():
            # PROTECTION 1b: never score a broken row, and never call it "ok"
            problems = row_problems(r)
            if problems:
                manual.append({'id': r['transaction_id'], 'problem': '; '.join(problems)})
                box.warning(f"{r['transaction_id']}: NOT SCORED ({'; '.join(problems)})")
                manual_table.dataframe(pd.DataFrame(manual), hide_index=True)
            else:
                s = score(r['amount'], r['customer_typical_amount'],
                          r['transactions_last_hour'], r['minutes_since_previous'],
                          r['account_age_days'])
                if s > cutoff:
                    flagged.append({'id': r['transaction_id'], 'amount': r['amount'],
                                    'typical': r['customer_typical_amount'],
                                    'last_hour': r['transactions_last_hour'],
                                    'score': round(s, 3)})
                    box.error(f"{r['transaction_id']}: ${r['amount']:.2f}  ->  REVIEW (score {s:.3f})")
                else:
                    box.info(f"{r['transaction_id']}: ${r['amount']:.2f}  ->  ok (score {s:.3f})")

            scored = i + 1 - len(manual)
            counts.write(f'Received **{i + 1}** of {len(stream)}.  Sent to review: '
                         f'**{len(flagged)}**.  Not scored: **{len(manual)}**')

            # PROTECTION 2: warn when the flag rate is far from the review budget.
            # Wait until we'd expect at least 10 flags, so a few rows can't trigger it.
            expected = scored * pct / 100
            if expected >= 10:
                rate = len(flagged) / scored
                drift = rate > 2 * pct / 100 or rate < pct / 100 / 2
                if drift:
                    drift_box.warning(
                        f'**These transactions don\'t look like the history the model learned '
                        f'from.** {rate:.1%} are being flagged, but the cutoff was set to flag '
                        f'{pct}%. That is {len(flagged)} cases instead of about {expected:.0f}, '
                        'so the review budget no longer holds.\n\n'
                        '**What to do:** work the review list from the top (it is sorted by '
                        'score, most unusual first) and stop when you reach your capacity. '
                        "Don't move the slider to make this warning go away. Tell the model "
                        'owner: the model needs retraining on recent transactions, for '
                        'example after a holiday season or a new market.')
                else:
                    drift_box.empty()

            if flagged:
                table.dataframe(pd.DataFrame(flagged).sort_values('score', ascending=False),
                                hide_index=True)
            time.sleep(pause)

        if not manual:
            manual_table.write('None.')

        # at the end, look at the answer key
        answer = stream.drop_duplicates('transaction_id').set_index('transaction_id')['needs_review']
        hits = sum(answer[f['id']] for f in flagged)
        msg = (f'Done. {len(flagged)} transactions were sent to review, '
               f'and {hits} of them really needed review. '
               f'In total, {answer.sum()} transactions needed review.')
        if manual:
            msg += f' {len(manual)} transactions were not scored and need a check by hand.'
        if drift:
            msg += ' The review budget was exceeded. See the warning above.'
        (st.warning if manual or drift else st.success)(msg)
