# GA-22 interface — Avonleigh import and donor merges

Conventions are as in the README. Everything not listed here keeps its behaviour from GA-15.

## Import

`POST /api/imports/avonleigh` with the export as the JSON body. It returns `200` with
`{donors, matched, gifts, declarations, claims}`, the number of each taken in (`matched`: supporters joined to an
existing donor of ours). The export is run once. A second run returns `409`.

```json
{
  "exportedOn": "2026-09-14",
  "campaigns": [{ "code": "LIGHTS", "name": "Light up a life", "targetPence": null, "startsOn": "2021-11-01", "status": "open" }],
  "supporters": [{ "ref": "AV-00412", "title": "Mrs", "firstName": "Ann", "lastName": "Pike", "email": "ann.pike@example.org", "houseNo": "7", "postcode": "BS23 1QT" }],
  "sameSupporters": [{ "avonleigh": "AV-00412", "brookmere": "BD-00173" }],
  "declarations": [{ "supporter": "AV-00412", "fromDate": "2023-02-01", "madeOn": "2023-02-01", "method": "paper", "endsFrom": null, "cancelledFrom": null }],
  "gifts": [{
    "ref": "AVG-018230", "supporter": "AV-00412", "campaign": "LIGHTS", "amountPence": 2500, "receivedOn": "2026-05-09",
    "channel": "platform", "platformRef": "GV-7730211",
    "refunds": [{ "on": "2026-05-20", "amountPence": 500, "kind": "refund" }]
  }],
  "claims": [{
    "quarter": "2026-Q2", "reference": "AV-GA-2026Q2", "filedAt": "2026-07-18T10:00:00.000Z",
    "items": [{ "gift": "AVG-018230", "amountPence": 2000, "reliefPence": 500 }],
    "repayments": [{ "gift": "AVG-011907", "reliefPence": 250 }]
  }]
}
```

- `refunds[].kind` is `refund` or `chargeback`.
- Their campaign codes: GEN and XMAS25 are our GEN and XMAS25. LIGHTS is retired into INMEM. MINIBUS becomes a
  campaign of ours with that code.
- Avonleigh's claims are not ours. They do not appear in `/api/claims`, and our quarters are filed as before.

## After the import

- A retired code (LIGHTS) is accepted wherever a campaign code is: `POST /api/donations`, the platform file,
  `GET /api/campaigns/:code`, `GET /api/totaliser/:code`, the donation feed's `campaign=` filter. It means INMEM, and
  responses show `INMEM`. The campaign list does not list LIGHTS separately.
- Imported gifts keep their `ref` and `platformRef`, and imported supporters keep their `ref`. A matched supporter's
  Avonleigh ref finds our donor, and the responses show our ref.
- `GET /api/donations/:ref` for an imported gift shows its refunds in `refundedPence` / `chargedBackOn` as for ours.

## Merging donors

| Method | Path | Body | Result |
|---|---|---|---|
| POST | `/api/donors/:ref/merge` | `{into}` | `200 {donor}`: the donor `into` finds, now holding both records' gifts and declarations. `409` if both refs find the same donor. |

After a merge, the merged-away ref finds the surviving donor everywhere a donor ref is accepted:
`GET /api/donors/:ref`, `POST /api/donations`, `POST /api/donors/:ref/declarations`, the donation feed's `donor=`
filter (which returns the whole merged history), and the platform file (by email). Responses show the survivor's ref.
Gifts keep their own refs. `into` may itself be a merged-away ref; it means the donor it finds.
