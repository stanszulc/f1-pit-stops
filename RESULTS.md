# F1 Pit Stop Prediction — Wyniki eksperymentów

## Najlepszy wynik: LB 0.94635 (xgb_baseline.csv)

## Tabela wyników

| Plik | Model | OOF AUC | LB Score | Opis |
|------|-------|---------|----------|------|
| baseline_lgb.csv | LightGBM | 0.924 | 0.93919 | Baseline LGB, raw features |
| xgb_baseline.csv | XGBoost | 0.932 | **0.94635** | ✅ Najlepszy! XGB, raw features |
| xgb_fold3.csv | XGBoost fold3 | 0.942 | 0.94409 | Tylko fold 3, gorszy niż ensemble |
| xgb_no2023.csv | XGBoost | 0.899 | 0.91390 | Bez roku 2023 — dużo gorszy |
| xgb_max_tyre.csv | XGBoost | 0.930 | 0.94572 | + MaxTyreLife per Race+Compound |
| xgb_interactions.csv | XGBoost | 0.932 | - | + interakcje TyreLife*Stint itp. |
| ensemble_lgb_xgb.csv | LGB+XGB | 0.926 | - | Ensemble 50/50, LGB ciągnie w dół |
| xgb_fe_final.csv | XGBoost | 0.928 | - | + LapsRemaining + MaxTyreLife |
| xgb_per_year.csv | XGBoost×4 | 0.921 | - | Osobne modele per rok — gorsze |
| xgb_per_race.csv | XGBoost×N | ~0.7 | - | Osobne modele per tor — za mało danych |

## Wnioski

1. **XGBoost > LightGBM** na tym datasecie (+0.007 OOF)
2. **Feature engineering nie pomógł** — XGBoost sam tworzy interakcje przez drzewa
3. **Rok 2023 to anomalia** — tylko 1% pitów vs ~27% w innych latach
4. **Usunięcie 2023 bardzo szkodzi** — test też ma te same anomalie
5. **Osobne modele per rok gorsze** — za mało danych, tracą kontekst między latami
6. **Osobne modele per tor** — za mało danych (~0.7 AUC)
7. **Ensemble LGB+XGB gorszy** — LGB słabszy i ciągnie średnią w dół
8. **LapsRemaining** — dobry feature domenowy ale nie poprawił OOF
9. **Fold 3 najlepszy** (0.942) ale ensemble 5 foldów bije pojedynczy fold na LB

## Kolumny w danych

| Kolumna | Opis | Ważność (gain) |
|---------|------|----------------|
| Year | Rok wyścigu | 885 ⭐ |
| Stint | Numer stintu | 811 ⭐ |
| TyreLife | Okrążenia na aktualnych oponach | 197 |
| Compound | Typ opon (SOFT/MEDIUM/HARD) | 147 |
| PitStop | Czy był pit na tym okrążeniu | 93 |
| RaceProgress | Postęp wyścigu 0-1 | 66 |
| LapTime_Delta | Zmiana czasu vs poprzednie okr. | 60 |
| Race | Nazwa wyścigu | 52 |
| LapNumber | Numer okrążenia | 44 |
| Position_Change | Zmiana pozycji | 36 |
| Position | Aktualna pozycja | 27 |
| LapTime (s) | Czas okrążenia | 22 |
| Cumulative_Degradation | Skumulowana degradacja | 15 |
| Driver | Kierowca | 10 |

## Anomalie w danych

- **2023**: tylko 1% pitów (vs ~27% w innych latach) — błąd w danych syntetycznych
- **Chinese GP 2022/2023**: 8 i 17 wierszy
- **French GP 2023/2024/2025**: 4, 32, 8 wierszy
- **Pre-Season Testing**: obecne w danych, inne zachowanie

## Pozostałe submissiony: 4

## Następne kroki
- Optuna tuning hiperparametrów XGBoost
- CatBoost jako alternatywny model
- Głębsza analiza anomalii 2023
