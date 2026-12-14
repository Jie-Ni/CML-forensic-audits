# Reuse the log axis and lineage colors from the trace-budget panels.
dir.create("figures", showWarnings = FALSE)
suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})
d <- read.csv("archive/budget.csv")
d$source <- factor(d$source, levels = c("R1-Qwen", "R1-Llama"))
d$rate <- d$above_zero / d$cases
d$accuracy <- d$correct / d$cases
cols <- c("R1-Qwen" = "#2563A8","R1-Llama" = "#0E9F78")
panel <- function(y, lab, top, breaks) {
  ggplot(d, aes(questions, .data[[y]], colour=source, group=source)) +
    geom_line(linewidth=.74) +
    geom_point(size=2.25) +
    scale_x_log10(breaks=c(10,20,50,100,199), labels=c(10,20,50,100,199)) +
    scale_y_continuous(limits=c(0,top), breaks=breaks) +
    scale_colour_manual(values=cols) +
    labs(x="Evaluated traces per student", y=lab, colour=NULL) +
    theme_classic(base_family="Arial",base_size=10) +
    theme(panel.grid.major.y=element_line(colour="#E7ECF3", linewidth=.24),
          axis.line=element_line(colour="#223047", linewidth=.3),
          axis.title=element_text(colour="#111827",size=9.5),
          axis.text=element_text(colour="#111827",size=9),
          plot.tag=element_text(face="bold",size=11,colour="#111827"),
          plot.tag.position=c(.008,.955),
          plot.margin=margin(5,10,1,12))
}
pair <- (panel("rate","Fraction above zero",.4,seq(0,.4,.1)) +
         panel("accuracy","Correct teacher fraction",1,seq(0,1,.25))) +
         plot_layout(guides="collect") + plot_annotation(tag_levels="a") &
         theme(legend.position="bottom",legend.margin=margin(0,0,0,0))
grDevices::cairo_pdf("figures/fig_budget.pdf",width=7.2,height=2.88,family="Arial",bg="white")
print(pair)
invisible(dev.off())
