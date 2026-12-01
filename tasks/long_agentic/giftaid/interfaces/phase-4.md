# GA-31 interface — disallowed gifts and the gift aid return

Conventions are as in the README. Everything not listed here keeps its behaviour from GA-22.

## Disallowed gifts

| Method | Path | Body | Result |
|---|---|---|---|
| POST | `/api/claims/disallowances` | `{letter, receivedOn, gifts: [{gift, donor}]}` | `200 {letter, receivedOn, gifts: [{gift, donor}]}`, with each `donor` shown as the ref the gift's donor has now. `404` if a gift is unknown. `400` if the list is empty, if a `donor` ref does not find the gift's donor, or if a gift has never been claimed, by us or by Avonleigh. `409` if the letter has already been entered or a gift on it has already been disallowed. A refused letter changes nothing. |

```json
{
  "letter": "HMRC-CC-2026-0417",
  "receivedOn": "2027-01-12",
  "gifts": [{ "gift": "D002817", "donor": "BD-00173" }, { "gift": "AVG-019002", "donor": "AV-00460" }]
}
```

- `donor` is the ref the gift was claimed under. It may be a merged-away ref, or an Avonleigh ref of a supporter who is
  now one of ours; it counts if it finds the gift's donor.
- From then on the gift qualifies for no relief and is never claimed again.
- The next claim repays whatever relief is still claimed on the gift: everything claimed on it, on any claim, ours or
  Avonleigh's, less everything repaid on it. A gift appears at most once in a claim's `repayments`. For a disallowed gift
  the `reason` is `disallowed`.

## Return

| Method | Path | Query | Result |
|---|---|---|---|
| GET | `/api/returns/giftaid` | `?from=2024-Q3&to=2026-Q4` | `200` (below). `400` for a malformed quarter or `from` after `to`. `409` if a quarter in the range has not been claimed by us yet. |

```json
{
  "from": "2024-Q3",
  "to": "2026-Q4",
  "lines": [
    { "quarter": "2024-Q3", "campaign": "CHAPEL", "gifts": 14, "giftsPence": 97500,
      "claimedPence": 24375, "repaidPence": 0, "claimedLatePence": 0, "eligiblePence": 24375 }
  ],
  "totals": { "claimedPence": 0, "repaidPence": 0, "claimedLatePence": 0, "eligiblePence": 0 }
}
```

- A gift's quarter is the quarter of its `receivedOn`. Its campaign is the one it belongs to now.
- There is one line for each quarter and campaign that has at least one gift, ordered by quarter and then campaign
  code. `gifts` counts those gifts, and `giftsPence` is their `amountPence` less `refundedPence`. The old minus-gift
  rows are refunds, not gifts.
- `claimedPence` is the relief claimed on those gifts on the claim for that quarter: ours, or for Avonleigh's gifts up
  to 2026-Q2, Avonleigh's.
- `repaidPence` is the relief repaid on those gifts on any claim, ours or Avonleigh's, whatever the reason.
- `claimedLatePence` is the relief claimed on those gifts on a later claim.
- `eligiblePence` is the relief the gifts qualify for as things stand: none for a disallowed gift.
- `totals` sums the lines.
