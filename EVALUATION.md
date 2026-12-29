# Second round of evaluation

These checks compare three page representations on the same images. The CNN and the preprocessing parameters remain frozen. Accuracy means balanced accuracy across same and different pairs. Each detector uses its own CATMuS validation threshold, unchanged across collections.

- **CNN** uses the original 128-dimensional output.
- **Shape** uses only the distribution of paired edge angles at four contour distances. This skips convolutional inference. The descriptor was explored previously on the original Beowulf window.
- **Joint** uses the CNN output, intermediate response averages and root mean squares, and the contour distribution. Fit a regularized discriminant projection on 47 training books. Choose the feature combination and regularization on the seven CATMuS validation books, from the seven nonempty feature subsets and regularization values 0.1, 1 and 10. All three views at 0.1 had the best validation balanced accuracy. Never evaluate these choices on the new panels before freezing the candidates.

## Fresh evaluation panels

1. The 85 files in external.json are the first five available pages per volume for 17 other CATMuS books from eight institutions represented by two or more volumes each. No book was in the original split. Report all pairs and the harder same-institution subset. These are book identity proxies. Files come from the same upstream collection.
2. Electronic Beowulf folios 143, 150–155, 191–196 and 198, both recto and verso, give 14 previously unused sides from each of two hands. Measure same-hand comparison on all distinct pairs and false alarms within each uninterrupted range of at least four sides. These additional pages share a volume and writers with the earlier study. They test transfer across folios, not generalization to new hands.
3. Artificial A–B–A switches within the two new 14-side sets provide a localization check. Use 200 seeded 3+3+3 draws of distinct pages per trial and 200 nine-page one-hand controls. Controls and constructed sequences reuse pages across trials and are not independent observations.

Report all three frozen alternatives, including regressions. The original eight CATMuS test books and earlier Beowulf windows remain useful diagnostic sets. They are already known, so report them separately. Preserve the historical checkpoint and its reported decisions.
