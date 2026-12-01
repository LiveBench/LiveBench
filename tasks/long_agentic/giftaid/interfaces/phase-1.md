# GA-07 interface — refunds, chargebacks and moving gifts

Conventions are as in the README (errors, `YYYY-MM-DD` dates, whole pence). Everything not listed here keeps its current
behaviour.

## Gifts

Every gift response has this shape (the fields up to `note` are as before):

```json
{
  "ref": "D004211",
  "donor": "BD-00173",
  "campaign": "GARDEN",
  "amountPence": 5000,
  "receivedOn": "2026-02-14",
  "channel": "online",
  "platformRef": null,
  "refundOf": null,
  "note": null,
  "refundedPence": 2000,
  "chargedBackOn": null
}
```

- `amountPence` is what the donor gave and never changes. `refundedPence` is everything given back on the gift so far,
  from refunds and any chargeback, including the old minus-gift rows already in the history.
- `chargedBackOn` is the date of the chargeback, or `null`.

| Method | Path | Body | Result |
|---|---|---|---|
| POST | `/api/donations/:ref/refund` | `{on, amountPence?}` | `200 {donation}`. `amountPence` defaults to everything not yet given back. `409` if it is more than that, or the gift has been charged back. `400` if `on` is before the gift's `receivedOn`. |
| POST | `/api/donations/:ref/chargeback` | `{on}` | `200 {donation}`: everything not yet given back goes back. `409` if the gift has already been charged back. `400` if `on` is before `receivedOn`. |
| POST | `/api/donations/:ref/move` | `{campaign}` | `200 {donation}` with the new campaign. `409` if that campaign is closed. |
| POST | `/api/donations` | as before | a negative `amountPence` is now refused with `400`; use the refund endpoint. |
| GET | `/api/donations`, `/api/donations/:ref` | as before | each gift in the shape above. The feed keeps its entries: one per gift, plus the old minus-gift rows already in the history. Refunds and chargebacks recorded from now on do not add entries. |

The refund and chargeback endpoints only apply to gifts (not to the old minus-gift rows: `400`).

## Platform payout file

`POST /api/imports/platform` accepts an optional extra column `type`: `gift` (the default when it is blank or missing)
or `chargeback`. A chargeback row carries the `platform_ref` of the gift being taken back and, in `date`, the day of the
chargeback; the other columns may be blank. A chargeback row for a gift already charged back is skipped. A gift row whose `platform_ref` is already
recorded is skipped, as before. The response is as before, with `chargebacks` added:
`{imported, chargebacks, newDonors, skipped}`.

## Claims

A claim (`POST /api/claims`, `GET /api/claims/:quarter`) has this shape:

```json
{
  "quarter": "2026-Q1",
  "reference": "BH-GA-2026Q1",
  "filedAt": "2026-04-21T09:30:00.000Z",
  "giftsPence": 2245000,
  "reliefPence": 561250,
  "repaidPence": 1250,
  "netReliefPence": 560000,
  "items": [{ "donationRef": "D004211", "donorRef": "BD-00173", "receivedOn": "2026-02-14", "amountPence": 5000, "reliefPence": 1250 }],
  "repayments": [{ "donationRef": "D003977", "donorRef": "BD-00088", "receivedOn": "2025-11-02", "reliefPence": 1250, "reason": "refund" }]
}
```

- `items` are the gifts claimed on this claim: `amountPence` is the amount claimed on, `reliefPence` the relief claimed.
  `giftsPence` and `reliefPence` are their totals.
- `repayments` give back relief claimed on an earlier claim. `reason` is `refund` or `chargeback`. `repaidPence` is
  their total, and `netReliefPence` is `reliefPence - repaidPence`.
- The claims already filed show `repaidPence: 0` and no repayments.

| Method | Path | Body / query | Result |
|---|---|---|---|
| GET | `/api/claims/preview` | `?quarter=` | `200 {claim}` in the shape above, without `reference` and `filedAt`: exactly what `POST /api/claims` for that quarter would file now. `409` if the quarter is filed. |
| POST | `/api/claims` | `{quarter}` | as before (`201 {claim}`, `409` once filed, quarters in order), in the shape above. |
| GET | `/api/claims` | | as before; each claim now also has `repaidPence` and `netReliefPence`. |
| GET | `/api/claims/:quarter/summary` | | as before; each `byCampaign` entry also has `repaidPence`. Gifts count under the campaign they belong to now. |

## Monthly spreadsheet

`GET /api/exports/monthly?month=` keeps its columns. The gift lines are every gift received in the month (as given),
plus one line for each refund or chargeback made in the month. On those lines `ref` is the gift's ref, `date` is the
refund or chargeback date, `amount_pence` is negative, and `channel` is `refund` or `chargeback`. In the totals,
`month_gifts_pence` is the sum of that campaign's lines, and `raised_to_date_pence` is what the campaign has raised. Every line uses the gift's current campaign.
