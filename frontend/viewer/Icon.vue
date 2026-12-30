<script setup>
defineProps({ name: String })
const paths = {
  cases: 'M3 5h18v15H3z M3 10h18 M8 10v10 M12 14h5 M12 17h3',
  search: 'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0 M15 15l6 6',
  upload: 'M12 16V3m-5 5 5-5 5 5 M4 14v6h16v-6',
  download: 'M12 3v13m-5-5 5 5 5-5 M4 17v4h16v-4',
  report: 'M5 3h9l5 5v13H5z M14 3v5h5 M9 12h6 M9 16h5',
  archive: 'M3 4h18v5H3z M5 9v11h14V9 M10 13h4',
  scan: 'M3 9V4h5 M16 4h5v5 M3 15v5h5 M16 20h5v-5 M3 12h18 M9 9a4 4 0 0 1 6 0 M9 15a4 4 0 0 0 6 0',
  edit: 'M5 15 17 3l4 4L9 19l-5 1z M14 6l4 4',
  open: 'M3 7V5a1 1 0 0 1 1-1h6l2 3h7a2 2 0 0 1 2 2v1 M3 7v12h16l3-9H6l-3 9',
  layers: 'M2 7 12 2l10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
  window: 'M12 3a9 9 0 0 0 0 18 9 9 0 0 0 0-18 M12 3v18 M15 5v14 M18 7v10',
  pan: 'M12 2v20 M2 12h20 M9 5l3-3 3 3 M9 19l3 3 3-3 M5 9l-3 3 3 3 M19 9l3 3-3 3',
  zoom: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M15 15l6 6 M10 7v6 M7 10h6',
  ruler: 'M3 15 15 3l6 6L9 21z M6 12l3 3 M9 9l2 2 M12 6l3 3',
  point: 'M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0 M15 10a3 3 0 1 0-6 0 3 3 0 0 0 6 0',
  reset: 'M4 10a8 8 0 1 1 1.8 8 M4 4v6h6',
  close: 'M6 6l12 12 M18 6 6 18',
  prev: 'M15 5l-7 7 7 7', next: 'M9 5l7 7-7 7',
  sliders: 'M3 7h4m4 0h10M3 17h10m4 0h4 M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0 M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  pulse: 'M2 12h5l3-9 4 18 3-9h5',
  eye: 'M2 12s4-7 10-7 10 7 10 7-4 7-10 7-10-7-10-7 M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  trash: 'M3 6h18 M9 6V3h6v3 M6 6l1 15h10l1-15 M10 10v7 M14 10v7',
  demo: 'M4 4h16v16H4z M10 9l5 3-5 3z',
}
</script>
<template>
  <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
       stroke-linecap="round" stroke-linejoin="round"><path :d="paths[name]"/></svg>
</template>
