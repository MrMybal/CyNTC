# Build the CyNTC manual

Use Node.js 22+ and npm. The official CyDoc **library 0.2.0** is retained as a package archive under `vendor/`; it is not the unrelated registry package or the Studio version. The archive was packed from the official CyDoc checkout at commit `3d6b2f5` with its existing built library. Its integrity and generation dependencies are recorded in `package-lock.json`.

From the repository root:

```sh
npm ci --prefix .CyDocBuild
npm run build --prefix .CyDocBuild
npm run check --prefix .CyDocBuild
```

Both commands regenerate `../Documentation/`. Edit `manual/en`, translate every page into `manual/fr` with matching IDs and anchors, then regenerate. Increment `revision` and the translated `sourceRevision` together only after updating the translation. Keep project guidance in `DocAI.md`; the build copies it beside the reader, outside the human navigation.

Open `Documentation/Documentation.html` directly from disk. Distribute that file, `DocAI.md` and the complete `DocData/` directory. The reader needs no Node.js, server, CDN or network connection. No optional media modules are enabled.

CyDoc owns its library and reader notices. Additional dependency notices retained under `assets/notices/` are copied into `DocData/assets/notices/` during generation. Never patch generated reader bundles or data files by hand.
