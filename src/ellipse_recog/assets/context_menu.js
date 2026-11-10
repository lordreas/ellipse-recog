window.addEventListener("contextmenu", function (event) {
  const graph = event.target && event.target.closest && event.target.closest("#query-graph");
  if (graph) {
    event.preventDefault();
  }
});
