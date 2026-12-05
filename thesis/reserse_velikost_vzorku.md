# Rešerše: jak určit potřebnou velikost trénovacího vzorku

Soubor je jen pro vás, do práce nepatří. V práci se na publikace jen odkážete (kapitola 2.5 a 6). U každé je shrnutí, co tvrdí a jak souvisí s naší pomůckou. Všechny údaje (autoři, časopis, rok, DOI) jsem ověřil na webu 24. 11. 2026.

## Co si přečíst a v jakém pořadí

1. **Viering a Loog (2023)**: přehled o tom, jak learning curves vypadají. Stačí úvod a část o tvarech křivek (mocninná funkce, exponenciála). Dá vám slovník a obecný rámec.
2. **Figueroa a kol. (2012)**: přesně to, co chceme v notebooku 3, tedy extrapolace learning curve z malého vzorku. Krátký, čtivý článek, otevřený přístup.
3. **Riley a kol. (2020)**: statistický přístup bez trénování. Přečtěte „Summary points“ a úvod, výpočetní detaily přeskočte.
4. **Perlich a kol. (2003)**: jen abstrakt a závěry. Potvrzuje to, co ukazuje naše pomůcka: jednodušší model vyhrává při malých datech, stromy při velkých.

Ostatní stačí znát z tohoto shrnutí.

## Přístup 1: empirický, learning curves

**Cortes, C., Jackel, L. D., Solla, S. A., Vapnik, V., & Denker, J. S. (1994).** Learning curves: Asymptotic values and rate of convergence. *Advances in Neural Information Processing Systems 6*, 327–334.
- Jeden z prvních článků, který learning curves používá k odhadu, kolik dat klasifikátor potřebuje. Chyba na testu je vždy větší než na tréninku a s rostoucím vzorkem se obě sbíhají ke společné hodnotě (strop daný daty). Chybu pro velké vzorky modelují jako mocninnou funkci.
- Pro nás: teoretický základ toho, co ukazuje pomůcka (trénovací a validační křivka se k sobě blíží).

**Provost, F., Jensen, D., & Oates, T. (1999).** Efficient progressive sampling. *Proceedings of the 5th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 23–32. https://doi.org/10.1145/312129.312188
- Mít obrovská data neznamená, že je algoritmus musí použít všechna. Progresivní vzorkování začne s malým vzorkem a zvětšuje ho, dokud se přesnost zlepšuje; geometrický rozvrh velikostí (každý vzorek násobkem předchozího) je asymptoticky efektivní.
- Pro nás: přesně tak je postavená mřížka velikostí v předpočtu (200, 500, 1 000, 2 000, … 700 000) a otázka „kdy přestat přidávat data“.

**Perlich, C., Provost, F., & Simonoff, J. S. (2003).** Tree induction vs. logistic regression: A learning-curve analysis. *Journal of Machine Learning Research, 4*, 211–255.
- Velké srovnání na mnoha datasetech: logistická regrese je lepší pro malé trénovací množiny, stromy pro velké; learning curves se často kříží, takže „který model je lepší“ závisí na velikosti dat.
- Pro nás: nejlepší opora pro tvrzení v notebooku 3 (mělký strom a logistická regrese vyhrávají při malém vzorku, hlubší stromy při velkém).

**Viering, T., & Loog, M. (2023).** The shape of learning curves: A review. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 45*(6), 7799–7819. https://doi.org/10.1109/TPAMI.2022.3220744
- Přehledový článek: definice learning curve, jak se odhaduje a jaké tvary má. Křivky často mají tvar mocninné funkce nebo exponenciály, ale autoři zdůrazňují, že jsou překvapivě rozmanité a žádný univerzální model neexistuje.
- Pro nás: hlavní citace pro learning curves obecně a zároveň poctivé upozornění, že extrapolace mocninnou funkcí nemusí vždy sedět.

## Přístup 2: extrapolace z malých vzorků

**Mukherjee, S., Tamayo, P., Rogers, S., Rifkin, R., Engle, A., Campbell, C., Golub, T. R., & Mesirov, J. P. (2003).** Estimating dataset size requirements for classifying DNA microarray data. *Journal of Computational Biology, 10*(2), 119–142. https://doi.org/10.1089/106652703321825928
- Proloží learning curve inverzní mocninnou funkcí a z ní odhadne, kolik vzorků bude potřeba pro budoucí experimenty. Přidává permutační test významnosti.
- Pro nás: původní zdroj metody, kterou použijeme.

**Figueroa, R. L., Zeng-Treitler, Q., Kandula, S., & Ngo, L. H. (2012).** Predicting sample size required for classification performance. *BMC Medical Informatics and Decision Making, 12*, 8. https://doi.org/10.1186/1472-6947-12-8
- Proloží inverzní mocninnou funkci body learning curve získanými na malém trénovacím vzorku (vážené nelineární nejmenší čtverce) a předpoví výkon při větších vzorcích. Předpovědi ověřili na skutečných větších vzorcích.
- Pro nás: přímá předloha pro úkol v notebooku 3 („proložte křivku vzorky do 5 000 zákazníků a předpovězte, kdy model dosáhne 95 % stropu“).

**Beleites, C., Neugebauer, U., Bocklitz, T., Krafft, C., & Popp, J. (2013).** Sample size planning for classification models. *Analytica Chimica Acta, 760*, 25–33. https://doi.org/10.1016/j.aca.2012.11.007
- Velikost trénovacího vzorku se dá určit z learning curve, ale na ověření výkonu (test) je potřeba často mnohem víc vzorků než na trénování; při malém testovacím vzorku nejistota měření learning curve úplně zakryje.
- Pro nás: zdůvodnění, proč máme velký validační a testovací vzorek (100 000 zákazníků) a proč učíme opakování (tečky v pomůcce).

## Přístup 3: statistická pravidla bez trénování

**Peduzzi, P., Concato, J., Kemper, E., Holford, T. R., & Feinstein, A. R. (1996).** A simulation study of the number of events per variable in logistic regression analysis. *Journal of Clinical Epidemiology, 49*(12), 1373–1379. https://doi.org/10.1016/S0895-4356(96)00236-3
- Simulační studie: málo „událostí“ (u nás odchodů) na jeden atribut vede k vychýleným a nepřesným koeficientům logistické regrese. Odtud známé pravidlo aspoň 10 událostí na proměnnou (EPV ≥ 10).
- Pro nás: u 7 atributů a 9 % odcházejících by pravidlo chtělo aspoň 70 odcházejících, tedy zhruba 780 zákazníků. Logistická regrese v pomůcce opravdu dosáhne 95 % stropu už kolem 2 000 zákazníků, takže řádově souhlasí.

**Vittinghoff, E., & McCulloch, C. E. (2007).** Relaxing the rule of ten events per variable in logistic and Cox regression. *American Journal of Epidemiology, 165*(6), 710–718. https://doi.org/10.1093/aje/kwk052
- Pravidlo 10 EPV může být příliš přísné; v mnoha situacích stačí méně.

**van Smeden, M., de Groot, J. A. H., Moons, K. G. M., Collins, G. S., Altman, D. G., Eijkemans, M. J. C., & Reitsma, J. B. (2016).** No rationale for 1 variable per 10 events criterion for binary logistic regression analysis. *BMC Medical Research Methodology, 16*, 163. https://doi.org/10.1186/s12874-016-0267-3
- Opora pro pravidlo EPV je slabá; velikost vzorku závisí i na dalších věcech.

**Riley, R. D., Ensor, J., Snell, K. I. E., Harrell, F. E., Martin, G. P., Reitsma, J. B., Moons, K. G. M., Collins, G., & van Smeden, M. (2020).** Calculating the sample size required for developing a clinical prediction model. *BMJ, 368*, m441. https://doi.org/10.1136/bmj.m441
- Místo pravidla palce výpočet minimální velikosti vzorku podle počtu parametrů, podílu události a očekávané kvality modelu, tak aby se model nepřeučil a přesně odhadl celkové riziko. Výslovně říká, že potřebná velikost je specifická pro situaci.
- Pro nás: nejlepší současná citace pro „statistický odhad velikosti vzorku“, o který žádal vedoucí. Platí ale hlavně pro regresní modely, ne pro stromy a neuronové sítě.

## Shrnutí pro práci (jak to použít)

- **Empirický přístup** (learning curves) funguje pro jakýkoli model, ale vyžaduje trénování na mnoha velikostech. To dělá naše pomůcka.
- **Extrapolace** šetří trénování na velkých vzorcích, ale závisí na tom, jestli křivka opravdu má tvar mocninné funkce (Viering a Loog upozorňují, že ne vždy). V notebooku 3 to ověříme na našich datech.
- **Statistická pravidla** nepotřebují trénování vůbec, ale jsou odvozená pro regresní modely a dávají spíš dolní mez.
- V práci stačí tyto tři přístupy popsat v kapitole 2.5 v jednom až dvou odstavcích, s odkazy výše, a v kapitole 6 uvést, který jsme použili a proč.
