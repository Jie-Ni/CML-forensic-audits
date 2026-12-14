# Run with Rscript --vanilla rebuild_figure2.R from the extracted folder.
# Adapted from the original Figure 2 script. Use one common complete-case join.
dir.create("figures", showWarnings = FALSE)
suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(patchwork)
})

palette <- c(
  cml = "#0E9F78",
  cml_dark = "#047857",
  cml_soft = "#CDEFE4",
  baseline = "#D95F02",
  baseline_dark = "#A94400",
  baseline_soft = "#F6D7BF",
  qwen = "#2563A8",
  qwen_soft = "#D8E6F7",
  llama = "#0E9F78",
  llama_soft = "#D7EFE6",
  neutral = "#6B7280",
  slate = "#223047",
  light = "#E7ECF3",
  pale = "#F7F9FC",
  ink = "#111827",
  gold = "#C89211",
  purple = "#7C6BB5"
)

pc <- function(name) unname(palette[[name]])

theme_nature <- function(base_size = 6.8) {
  theme_classic(base_size = base_size, base_family = "Arial") +
    theme(
      plot.background = element_rect(fill = "white", colour = NA),
      panel.background = element_rect(fill = "white", colour = NA),
      panel.border = element_blank(),
      axis.line = element_line(colour = pc("slate"), linewidth = 0.30),
      axis.ticks = element_line(colour = pc("slate"), linewidth = 0.25),
      axis.text = element_text(colour = pc("ink"), size = rel(0.88)),
      axis.title = element_text(colour = pc("ink"), size = rel(0.95)),
      plot.title = element_text(face = "bold", size = rel(1.05), colour = pc("ink"), hjust = 0),
      plot.subtitle = element_text(size = rel(0.82), colour = "#536172", hjust = 0),
      strip.background = element_rect(fill = pc("pale"), colour = "#D8DFEA", linewidth = 0.25),
      strip.text = element_text(face = "bold", colour = pc("ink"), size = rel(0.84)),
      legend.title = element_blank(),
      legend.text = element_text(size = rel(0.80), colour = pc("ink")),
      legend.key.height = unit(0.12, "in"),
      legend.key.width = unit(0.23, "in"),
      legend.background = element_blank(),
      legend.box.background = element_blank(),
      panel.grid.major.y = element_line(colour = "#EEF2F7", linewidth = 0.20),
      panel.grid.major.x = element_blank(),
      panel.grid.minor = element_blank(),
      plot.margin = margin(4, 5, 4, 5)
    )
}

panel_theme <- theme_nature(10) +
  theme(
    plot.tag = element_text(face = "bold", size = 12, colour = pc("ink")),
    plot.tag.position = c(0.038, 0.95)
  )

tile_text_colour <- function(values, midpoint = 0.82) {
  if_else(values >= midpoint, "white", pc("ink"))
}

lighten_hex <- function(hex, alpha = "33") {
  paste0(hex, alpha)
}

method_cols <- c("base-relative" = pc("baseline"), "CML" = pc("cml"), "CML+MTCR" = pc("cml_dark"))
roc_curve <- function(pos, neg) {
  thresholds <- sort(unique(c(pos, neg)), decreasing = TRUE)
  tibble(
    threshold = c(Inf, thresholds, -Inf),
    fpr = c(0, vapply(thresholds, function(t) mean(neg >= t), numeric(1)), 1),
    tpr = c(0, vapply(thresholds, function(t) mean(pos >= t), numeric(1)), 1)
  )
}


base <- "qwen2.5-7b"
teachers <- c("r1-distill-qwen-32b", "qwen2.5-14b", "r1-distill-llama-8b")
scores <- read.csv("archive/score_rows.csv", stringsAsFactors = FALSE) %>%
  filter(panel == "GSM8K")
stopifnot(!anyDuplicated(scores[c("student_id", "question_id", "scorer")]))
reference <- scores %>%
  filter(startsWith(student_id, "ctrlA"), scorer %in% teachers) %>%
  group_by(question_id, scorer) %>%
  summarise(ref = mean(mean_lp), n = n(), .groups = "drop")
stopifnot(nrow(reference) == 600, all(reference$n == 3))
responses <- scores %>% filter(!startsWith(student_id, "ctrlA"))
base_scores <- responses %>%
  filter(scorer == base) %>%
  select(student_id, question_id, base_lp = mean_lp)
decision_boundary_df <- responses %>%
  filter(scorer %in% teachers) %>%
  inner_join(reference, by = c("question_id", "scorer")) %>%
  inner_join(base_scores, by = c("student_id", "question_id")) %>%
  group_by(student_id, question_id) %>%
  filter(n() == 3) %>%
  summarise(
    base_relative_max = max(mean_lp - base_lp),
    cml_max_r = max(mean_lp - ref),
    .groups = "drop"
  ) %>%
  mutate(group = if_else(startsWith(student_id, "ctrlC"),
                         "human-reference null", "distilled suspects"))
pos <- decision_boundary_df %>% filter(group == "distilled suspects")
neg <- decision_boundary_df %>% filter(group == "human-reference null")
stopifnot(nrow(pos) == 1799, nrow(neg) == 600)
roc_df <- bind_rows(
  roc_curve(pos$base_relative_max, neg$base_relative_max) %>% mutate(method = "base-relative"),
  roc_curve(pos$cml_max_r, neg$cml_max_r) %>% mutate(method = "CML")
) %>% mutate(stratum = "all distilled")
auc <- roc_df %>% group_by(method) %>%
  summarise(area = sum(diff(fpr) * (head(tpr, -1) + tail(tpr, -1)) / 2), .groups = "drop")
stopifnot(abs(auc$area[auc$method == "CML"] - 0.996677) < 1e-6,
          abs(auc$area[auc$method == "base-relative"] - 0.530409) < 1e-6)
print(auc, digits = 8)

roc_plot_df <- roc_df %>%
  filter(stratum == "all distilled") %>%
  mutate(method = factor(method, levels = c("base-relative", "CML")))

p2a <- ggplot(decision_boundary_df, aes(base_relative_max, cml_max_r, colour = group, fill = group)) +
  annotate("rect", xmin = 0, xmax = Inf, ymin = -Inf, ymax = 0, fill = pc("baseline_soft"), alpha = 0.22) +
  annotate("rect", xmin = -Inf, xmax = Inf, ymin = 0, ymax = Inf, fill = pc("cml_soft"), alpha = 0.18) +
  geom_hline(yintercept = 0, colour = pc("cml_dark"), linetype = "dashed", linewidth = 0.34) +
  geom_vline(xintercept = 0, colour = pc("baseline_dark"), linetype = "dashed", linewidth = 0.34) +
  geom_point(shape = 21, size = 1.00, stroke = 0.16, alpha = 0.36) +
  annotate("label", x = -1.16, y = 0.35, label = "CML-positive\nregion", size = 2.95, lineheight = 0.86, colour = pc("cml_dark"), fill = "white", linewidth = 0, hjust = 0) +
  scale_colour_manual(values = c("human-reference null" = pc("baseline_dark"), "distilled suspects" = pc("cml_dark"))) +
  scale_fill_manual(values = c("human-reference null" = pc("baseline"), "distilled suspects" = pc("cml"))) +
  coord_cartesian(xlim = c(-1.45, 0.86), ylim = c(-1.45, 0.52), clip = "on") +
  labs(title = "Decision boundary", x = "base-relative max surplus", y = "CML max matched surplus") +
  panel_theme +
  theme(legend.position = "none")

p2b <- ggplot(roc_plot_df, aes(fpr, tpr, colour = method)) +
  annotate("segment", x = 0, xend = 1, y = 0, yend = 1, colour = "#C9D3E2", linetype = "dotted", linewidth = 0.34) +
  geom_line(linewidth = 0.78) +
  annotate("label", x = 0.11, y = 0.89, label = sprintf("CML\nAUROC %.3f", auc$area[auc$method == "CML"]), colour = pc("cml_dark"), fill = "white", linewidth = 0, size = 2.95, hjust = 0) +
  annotate("label", x = 0.49, y = 0.70, label = "base-relative", colour = pc("baseline_dark"), fill = "white", linewidth = 0, size = 2.95, hjust = 0) +
  scale_colour_manual(values = method_cols[c("base-relative", "CML")]) +
  scale_x_continuous(limits = c(0, 1), breaks = c(0, 0.5, 1)) +
  scale_y_continuous(limits = c(0, 1), breaks = c(0, 0.5, 1)) +
  labs(title = "Full ROC shift", x = "False-positive rate", y = "True-positive rate") +
  panel_theme +
  theme(legend.position = "none")


pair <- (p2a + p2b) + plot_annotation(tag_levels = "a")
grDevices::cairo_pdf("figures/fig_detection_pair.pdf", family = "Arial",
                     width = 7.2, height = 3.05, bg = "white")
print(pair)
invisible(dev.off())
