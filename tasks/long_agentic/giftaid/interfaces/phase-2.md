# GA-15 interface — declaration windows

Conventions are as in the README. Everything not listed here keeps its behaviour from GA-07.

## Declarations

A declaration (in `GET /api/donors/:ref` under `declarations`, and in the responses below) has this shape:

```json
{ "id": 247, "fromDate": "2022-05-01", "madeOn": "2026-03-26", "method": "phone", "endsFrom": null, "cancelledFrom": null }
```

A declaration covers a gift when `fromDate <= receivedOn`, and `receivedOn` is before `endsFrom` (when set), and
`receivedOn` is before `cancelledFrom` (when set). A gift is covered when any of the donor's declarations covers it.

| Method | Path | Body | Result |
|---|---|---|---|
| POST | `/api/donors/:ref/declarations` | `{madeOn, fromDate?, method}` | as before, `201 {declaration}`. `fromDate` may now be earlier than `madeOn`, but not more than four years before it (`400`). |
| POST | `/api/donors/:ref/declarations/:id/backdate` | `{fromDate}` | `200 {declaration}`. `400` if `fromDate` is later than the current `fromDate`, or more than four years before `madeOn`. |
| POST | `/api/donors/:ref/declarations/:id/end` | `{from, toldOn}` | `200 {declaration}` with `endsFrom = from`. `400` if `from` is before `toldOn`. `409` if the declaration has already been ended or cancelled. |
| POST | `/api/donors/:ref/declarations/:id/cancel` | `{from}` | `200 {declaration}` with `cancelledFrom = from`. `400` if `from` is before the declaration's `fromDate`. `409` if it has already been cancelled. Cancelling a declaration that has been ended is allowed. |

`404` if the declaration is not one of that donor's.

## Claims

A repayment's `reason` can now also be `declaration`: the gift is no longer covered.

The monthly spreadsheet's `gift_aid` column is `Y` when the gift is covered as things stand.
