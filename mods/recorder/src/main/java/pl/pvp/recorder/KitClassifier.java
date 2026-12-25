package pl.pvp.recorder;

import net.minecraft.client.network.ClientPlayerEntity;
import net.minecraft.entity.EquipmentSlot;
import net.minecraft.item.Item;
import net.minecraft.item.ItemStack;
import net.minecraft.item.Items;

import java.util.HashSet;
import java.util.Set;

/**
 * Infers the duel mode/kit from the local inventory for servers that do not announce it
 * in chat.  Only kits that are unambiguous are recognised; anything else returns null.
 */
public final class KitClassifier {
    public record Detected(String mode, String kit) {
    }

    private KitClassifier() {
    }

    public static Detected detect(ClientPlayerEntity p) {
        if (p == null) {
            return null;
        }
        Set<Item> items = new HashSet<>();
        var inv = p.getInventory();
        for (int i = 0; i < 36; i++) {
            add(items, inv.getStack(i));
        }
        add(items, p.getOffHandStack());
        add(items, p.getEquippedStack(EquipmentSlot.HEAD));
        add(items, p.getEquippedStack(EquipmentSlot.CHEST));
        add(items, p.getEquippedStack(EquipmentSlot.LEGS));
        add(items, p.getEquippedStack(EquipmentSlot.FEET));

        // Modes with a single signature item.
        if (items.contains(Items.MACE)) {
            return new Detected("mace", "Mace");
        }
        if (items.contains(Items.END_CRYSTAL) || items.contains(Items.RESPAWN_ANCHOR)) {
            return new Detected("crystal", "Crystal");
        }

        // Build UHC is the only common kit with water/lava buckets, webs AND a pickaxe.
        // Require at least two of these signals: other kits (SMP, ShieldlessSMP, ...) may carry a
        // single bucket or web and must not be mistaken for UHC.
        int uhcSignals = 0;
        if (items.contains(Items.WATER_BUCKET)) uhcSignals++;
        if (items.contains(Items.LAVA_BUCKET)) uhcSignals++;
        if (items.contains(Items.COBWEB)) uhcSignals++;
        if (items.contains(Items.DIAMOND_PICKAXE)) uhcSignals++;
        if (uhcSignals >= 2) {
            return new Detected("buhc", "UHC");
        }

        // Potion kits and SMP-like kits also carry a diamond sword/axe but are different modes.
        if (items.contains(Items.POTION) || items.contains(Items.SPLASH_POTION)
                || items.contains(Items.LINGERING_POTION) || items.contains(Items.ELYTRA)
                || items.contains(Items.TOTEM_OF_UNDYING) || items.contains(Items.ENDER_PEARL)
                || items.contains(Items.ENCHANTED_GOLDEN_APPLE)) {
            return null;
        }

        // CNTIER/mcbi "Shield Axe": diamond axe + shield + sword + bow/crossbow + diamond armour.
        if (items.contains(Items.DIAMOND_AXE) && items.contains(Items.SHIELD)
                && items.contains(Items.DIAMOND_SWORD)) {
            return new Detected("shield_axe", "Shield Axe");
        }

        // CNTIER/mcbi "Sword": diamond sword without an axe, UHC kit items or potions.
        if (items.contains(Items.DIAMOND_SWORD)) {
            return new Detected("sword", "Sword");
        }
        return null;
    }

    private static void add(Set<Item> items, ItemStack s) {
        if (s != null && !s.isEmpty()) {
            items.add(s.getItem());
        }
    }
}
