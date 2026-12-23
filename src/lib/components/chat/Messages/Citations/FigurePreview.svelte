<script lang="ts">
	import { getContext, onDestroy } from 'svelte';
	import { WEBUI_API_BASE_URL } from '$lib/constants';

	export let figure: { file_id: string; key: string; page: number };

	const i18n = getContext('i18n');
	let url = '';
	let loading = false;
	let failed = false;
	const controller = new AbortController();

	function close() {
		if (url) URL.revokeObjectURL(url);
		url = '';
	}

	onDestroy(() => {
		controller.abort();
		close();
	});

	async function toggle() {
		if (url) return close();
		if (loading) return;
		loading = true;
		failed = false;
		try {
			if (!/^[\w-]+$/.test(figure.file_id) || !/^[a-f0-9]{64}$/.test(figure.key)) {
				throw new Error();
			}
			const response = await fetch(
				`${WEBUI_API_BASE_URL}/files/${figure.file_id}/figures/${figure.key}`,
				{
					headers: { Authorization: `Bearer ${localStorage.token}` },
					signal: controller.signal,
					redirect: 'error'
				}
			);
			if (!response.ok || response.headers.get('content-type') !== 'image/jpeg') throw new Error();
			const blob = await response.blob();
			if (!controller.signal.aborted) url = URL.createObjectURL(blob);
		} catch {
			failed = true;
		} finally {
			loading = false;
		}
	}
</script>

<div class="my-1">
	<button
		class="rounded-lg border border-gray-200 dark:border-gray-700 px-3 py-1 text-xs hover:bg-gray-100 dark:hover:bg-gray-800"
		on:click={toggle}
		aria-expanded={!!url}
		disabled={loading}
	>
		{$i18n.t('Image')}{figure.page > 0 ? ` · ${$i18n.t('Page')} ${figure.page}` : ''}
		{loading ? ' …' : url ? ' −' : ' +'}
	</button>
	{#if failed}
		<span role="status" class="ml-2 text-xs">{$i18n.t('Preview unavailable')}</span>
	{:else if url}
		<img class="my-2 max-h-96 rounded-lg object-contain" src={url} alt={$i18n.t('Image')} />
	{/if}
</div>
