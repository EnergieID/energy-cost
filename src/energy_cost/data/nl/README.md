# About this data

This directory contains info on the Dutch energy market for small consumers
(kleinverbruik, connections up to 3 x 80 A electricity and G25 gas):
netbeheerder (grid operator) tariffs, government taxes and fees.

## Choices

- We cover the standard household connection: electricity `> 1 x 10 A t/m 3 x 25 A`
  (bemeten) and gas meter `G4/G6` with a standaardjaarverbruik (SJV) of
  500 - 4.000 m³. Dutch netbeheer tariffs are fixed amounts per year that depend
  on the connection capacity; other connection categories are not included yet.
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
  From 2027 the salderingsregeling ends, but suppliers refund the
  energiebelasting over returned electricity, so the net effect is unchanged.
  Supplier-side injection tariffs and terugleverkosten are out of scope here.
- Under the salderingsregeling the energiebelasting is legally due over *net*
  consumption (consumption minus return). The model bills the excise fee over
  gross consumption; feed it net consumption data if you want the saldering
  effect, or handle the netting at the contract level.
- There is no peak-capacity tariff for small consumers in the Netherlands, so
  no capacity rule is registered for the `nl` region.

## Sources

Energy tax (energiebelasting) and vermindering, from the Belastingdienst
(via Rijksoverheid/Belastingplan publications):
- https://www.belastingdienst.nl/wps/wcm/connect/bldcontentnl/belastingdienst/zakelijk/energiebelasting/
- https://www.energieteller.nl/energiebelasting/

Netbeheerder tariffs, set yearly by the ACM, published in the netbeheerders'
tarievenbladen:
- Liander: https://www.liander.nl/tarieven (Jaarlijkse netwerkkosten stroom/gas)
- Stedin: https://www.stedin.net/tarieven
- Enexis: https://www.enexis.nl/tarieven
- ACM: https://www.acm.nl/nl/energie/elektriciteit-en-gas/tarieven-energie/netbeheertarieven

More on how a Dutch energy bill is built up:
- https://www.rijksoverheid.nl/onderwerpen/energieprijzen/vraag-en-antwoord/hoe-is-de-energierekening-opgebouwd
