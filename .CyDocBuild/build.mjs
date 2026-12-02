import { readFile, copyFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { spawnSync } from 'node:child_process';

const root = dirname(fileURLToPath(import.meta.url));
const command = process.argv[2] ?? 'build';
if (!['build', 'check'].includes(command)) throw new Error('Expected build or check');
const pkg = JSON.parse(await readFile(join(root, 'node_modules/cydoc/package.json'), 'utf8'));
if (pkg.name !== 'cydoc' || pkg.version !== '0.2.0') {
  throw new Error('This manual requires the official CyDoc library 0.2.0');
}
const result = spawnSync(process.execPath, [join(root, 'node_modules/cydoc/tools/cli.mjs'), command, 'cydoc.config.json'], {
  cwd: root,
  stdio: 'inherit'
});
if (result.error) throw result.error;
if (result.status !== 0) process.exit(result.status ?? 1);
await copyFile(join(root, 'DocAI.md'), join(root, '../Documentation/DocAI.md'));
console.log(`CyNTC documentation generated with CyDoc ${pkg.version}.`);
