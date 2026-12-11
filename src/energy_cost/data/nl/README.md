# About this data

This directory contains info on the Dutch energy market for small consumers
(kleinverbruik, connections up to 3 x 80 A electricity and G25 gas):
netbeheerder (grid operator) tariffs, government taxes and fees.

## Choices

- We cover all kleinverbruik connection categories for electricity (`1x6A geschakeld`
  up to `3x80A`) and gas (`G4/G6` with any standaardjaarverbruik (sjv), up to `G25`,
  plus Enexis' `G25 met EVHI`). Distributor tariffs are fixed amounts per year that
  depend on the category, dispatched via `by_connection_category`; the meter's
  `connection_category` must be one of the labels in `__init__.py`. Unmetered
  (onbemeten) connections have no meter and are not included.
- The energiebelasting (energy tax) bands for gas are expressed per m³, as in
  Dutch law and on Dutch bills. **Gas meter values for the `nl` region must
  therefore be in m³**, unlike the Belgian gas data which is per MWh.
- The energiebelasting bands for electricity are expressed per MWh.
- The opslag duurzame energie (ODE) is € 0 since 2023 (folded into the
  energiebelasting), so no separate ODE entry exists.
- The vermindering energiebelasting (fixed annual reduction per electricity
  connection with a woonfunctie) is modelled as a negative fixed cost in the
  residential electricity fees.
- The salderingsregeling (net metering) means returned electricity carries no
  energy tax and no VAT; this is modelled with a 0% tax rate on injection.
  From 1 January 2027 the salderingsregeling ends: suppliers charge
  energiebelasting and VAT over *all* delivered electricity, while returned
  electricity earns a terugleververgoeding worth at least 50% of the *kale*
  leveringstarief (excl. energiebelasting, VAT and network costs) until 2030 —
  no energy tax is refunded. From 2027 the model is therefore exactly right as
  is: energiebelasting over gross consumption, 0% tax on injection.
  Supplier-side injection tariffs and terugleverkosten are out of scope here.
- Until 2027 the salderingsregeling applies and the energiebelasting is legally
  due over *net* consumption (consumption minus return). The model does not net;
  to model that period, feed it net consumption data or handle the netting at
  the contract level. (Netting via mirrored injection-side fees only works for
  flat rates; the energiebelasting is tiered, so band placement on net volume
  cannot be reproduced that way.)
- There is no peak-capacity tariff for small consumers in the Netherlands, so
  no capacity rule is registered for the `nl` region.

## Sources

Energy tax (energiebelasting) and vermindering, from the Belastingdienst
(via Rijksoverheid/Belastingplan publications):
- https://www.belastingdienst.nl/wps/wcm/connect/bldcontentnl/belastingdienst/zakelijk/energiebelasting/
- https://www.energieteller.nl/energiebelasting/

Netbeheerder tariffs, set yearly by the ACM, published in the netbeheerders'
tarievenbladen (per connection category):
- Liander: https://www.liander.nl/tarieven (Jaarlijkse netwerkkosten stroom/gas)
- Stedin: https://www.stedin.net/tarieven (Tarieven elektriciteit/gas kleinverbruik)
- Enexis: https://www.enexis.nl/tarieven (Maandelijkse netwerkkosten; totals incl. btw,
  modelled as the excl.-btw total per category)
- ACM: https://www.acm.nl/nl/energie/elektriciteit-en-gas/tarieven-energie/netbeheertarieven

More on how a Dutch energy bill is built up:
- https://www.rijksoverheid.nl/onderwerpen/energieprijzen/vraag-en-antwoord/hoe-is-de-energierekening-opgebouwd
